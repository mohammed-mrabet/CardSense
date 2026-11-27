#include <algorithm>
#include <chrono>
#include <filesystem>
#include <map>

#include <opencv2/imgproc.hpp>

#include "cardsense/scanner.hpp"

namespace cardsense {
namespace {
class Stopwatch {
public:
    double lap() {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - last_).count();
        last_ = now;
        return ms;
    }

private:
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

cv::Mat drawRegion(const cv::Mat& card, const MrzRegion& region) {
    cv::Mat overlay = card.clone();
    cv::rectangle(overlay, region.box, {255, 140, 0}, 2);
    for (const auto& line : region.lines) cv::rectangle(overlay, line, {40, 180, 40}, 2);
    return overlay;
}
}  // namespace

std::string_view toString(OcrEngine engine) {
    switch (engine) {
        case OcrEngine::Cnn: return "cnn";
        case OcrEngine::Svm: return "svm";
        case OcrEngine::Tesseract: return "tesseract";
    }
    return "?";
}

Scanner::Scanner(ScanOptions options) : options_(std::move(options)), ocr_(options_.ocr) {
    switch (options_.engine) {
        case OcrEngine::Cnn:
            glyphs_ = std::make_unique<CnnGlyphRecognizer>(options_.cnnModelPath);
            break;
        case OcrEngine::Svm: {
            const auto& model = options_.glyphModelPath;
            if (!model.empty() && std::filesystem::exists(model)) {
                glyphs_ = SvmGlyphRecognizer::load(model);
            } else {
                auto svm = SvmGlyphRecognizer::train(options_.mrzFontPath);
                if (!model.empty()) {
                    std::filesystem::create_directories(std::filesystem::path(model).parent_path());
                    svm->save(model);
                }
                glyphs_ = std::move(svm);
            }
            break;
        }
        case OcrEngine::Tesseract:
            break;
    }
    if (options_.crossCheckVisualZone && std::filesystem::exists(options_.visualTemplatePath)) {
        template_ = VisualTemplate::load(options_.visualTemplatePath);
        visualReader_ = std::make_unique<VisualZoneReader>(options_.ocr.tessdataPath);
    }
}

ScanResult Scanner::scan(const cv::Mat& bgr, DebugSink* debug) {
    ScanResult result;
    Stopwatch total, step;
    if (bgr.empty()) {
        result.error = "image vide ou illisible";
        return result;
    }

    // 1. Détection et redressement de la carte.
    result.detection = detectCard(bgr, options_.detector, debug);
    result.timings.detectMs = step.lap();
    double cardWidth = 0.0;
    if (result.detection) {
        result.card = warpToCard(bgr, result.detection->corners);
        const auto& q = result.detection->corners;
        cardWidth = (cv::norm(q[1] - q[0]) + cv::norm(q[2] - q[3])) / 2.0;
    } else if (options_.fallbackToFullImage) {
        result.usedFullImage = true;
        const double scale = static_cast<double>(kCardSize.width) / bgr.cols;
        cv::resize(bgr, result.card, cv::Size(), scale, scale, scale < 1 ? cv::INTER_AREA : cv::INTER_CUBIC);
        cardWidth = bgr.cols;
    } else {
        result.error = "carte introuvable dans l'image";
        return result;
    }
    result.timings.warpMs = step.lap();

    // 2. Localisation de la MRZ (et du sens de la carte).
    result.mrzRegion = locateMrz(result.card, debug);
    result.timings.locateMs = step.lap();
    if (result.mrzRegion && result.mrzRegion->upsideDown) cv::rotate(result.card, result.card, cv::ROTATE_180);
    if (debug) debug->add("03_carte_redressee", result.card);

    // 3. Qualité : mesurée sur la carte redressée, avant l'OCR.
    result.quality = assessQuality(result.card, cardWidth, options_.quality);
    result.timings.qualityMs = step.lap();

    if (!result.mrzRegion) {
        result.error = "MRZ introuvable sur la carte";
        result.timings.totalMs = total.lap();
        return result;
    }
    if (debug) debug->add("06_mrz_lignes", drawRegion(result.card, *result.mrzRegion));

    // 4. OCR : chaque ligne est préparée (agrandie, binarisée) puis lue.
    cv::Mat gray;
    cv::cvtColor(result.card, gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::Mat> prepared;
    for (const auto& box : result.mrzRegion->lines) prepared.push_back(ocr_.prepare(gray(box)));
    // TD1 : 3 lignes de 30 ; TD2 (36) ou TD3 (44) : d'après l'espacement des caractères.
    const int columns = prepared.size() == 3 ? 30 : estimateColumns(prepared.front(), {36, 44});

    const bool useGrid = options_.engine != OcrEngine::Tesseract;
    std::vector<std::string> lines;
    for (std::size_t i = 0; i < prepared.size(); ++i) {
        OcrLine line;
        if (useGrid) {
            const auto cells = segmentCells(prepared[i], columns);
            std::vector<cv::Mat> crops;
            for (const auto& cell : cells) crops.push_back(prepared[i](cell));
            for (const auto& p : glyphs_->classify(crops)) {
                line.grid.push_back(p.character);
                if (p.confidence > 0) line.minConfidence = std::min(line.minConfidence, p.confidence);
            }
            if (debug) {
                cv::Mat view;
                cv::cvtColor(prepared[i], view, cv::COLOR_GRAY2BGR);
                for (const auto& cell : cells) cv::rectangle(view, cell, {0, 140, 255}, 1);
                debug->add("08_grille_ligne_" + std::to_string(i + 1), view);
            }
            lines.push_back(line.grid);
        } else {
            auto reading = ocr_.read(gray(result.mrzRegion->lines[i]));
            line.tesseract = reading.text;
            line.confidence = reading.confidence;
            line.aligned = alignToGrid(reading, columns, &ocr_);
            lines.push_back(line.aligned);
        }
        if (debug) debug->add("07_ocr_ligne_" + std::to_string(i + 1), prepared[i]);
        result.ocrLines.push_back(std::move(line));
    }
    result.engineUsed = std::string(toString(options_.engine));
    auto parsed = mrz::parse(lines, options_.parse);
    result.timings.ocrMs = step.lap();

    // 5. Champs, corrections et sommes de contrôle.
    result.timings.parseMs = step.lap();
    if (parsed) {
        result.document = std::move(*parsed.document);
        if (!result.document->checksValid()) result.error = "MRZ lue mais une somme de contrôle ne correspond pas";
        else if (!result.document->valid()) result.error = "MRZ lue mais code pays inconnu ou nom invalide";
        // 6. Contrôle croisé avec les champs imprimés, si le modèle de carte est connu.
        if (template_ && result.document->checksValid() && template_->appliesTo(*result.document)) {
            cv::Rect mrzLines = result.mrzRegion->lines.front();
            for (const auto& line : result.mrzRegion->lines) mrzLines |= line;
            result.visual = crossCheck(*result.document, result.card, *template_, *visualReader_, mrzLines);
            if (!result.visual->consistent() && result.error.empty())
                result.error = "la MRZ contredit le nom imprimé sur la carte";
        }
        result.timings.visualMs = step.lap();
    } else {
        result.error = parsed.error ? parsed.error->message : "MRZ illisible";
    }
    result.timings.totalMs = total.lap();
    return result;
}

}  // namespace cardsense
