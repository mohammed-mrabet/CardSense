#include "cardsense/glyphs.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <fstream>
#include <stdexcept>

#include <opencv2/freetype.hpp>
#include <opencv2/imgproc.hpp>

namespace cardsense {
namespace {

struct Component {
    int left, right, top, bottom;
    double center() const { return (left + right) / 2.0; }
};

// Composantes d'encre d'une ligne, fusionnées quand elles se recouvrent horizontalement
// (caractère cassé par le seuillage) ; le bruit trop petit est ignoré.
std::vector<Component> inkComponents(const cv::Mat& lineBinary) {
    cv::Mat ink = lineBinary < 128, labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(ink, labels, stats, centroids, 8);
    std::vector<Component> out;
    const int minHeight = std::max(3, lineBinary.rows / 6);
    for (int i = 1; i < n; ++i) {
        const int x = stats.at<int>(i, cv::CC_STAT_LEFT), y = stats.at<int>(i, cv::CC_STAT_TOP);
        const int w = stats.at<int>(i, cv::CC_STAT_WIDTH), h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (h < minHeight || stats.at<int>(i, cv::CC_STAT_AREA) < 6) continue;
        out.push_back({x, x + w - 1, y, y + h - 1});
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.left < b.left; });
    std::vector<Component> merged;
    for (const auto& c : out) {
        if (!merged.empty()) {
            auto& last = merged.back();
            const int overlap = std::min(last.right, c.right) - std::max(last.left, c.left);
            if (overlap > 0.5 * std::min(last.right - last.left, c.right - c.left)) {
                last = {std::min(last.left, c.left), std::max(last.right, c.right), std::min(last.top, c.top),
                        std::max(last.bottom, c.bottom)};
                continue;
            }
        }
        merged.push_back(c);
    }
    return merged;
}

}  // namespace

std::vector<cv::Rect> segmentCells(const cv::Mat& lineBinary, int columns) {
    const auto comps = inkComponents(lineBinary);
    std::vector<cv::Rect> cells;
    if (comps.size() < 2) return cells;
    double offset = comps.front().left;
    double pitch = static_cast<double>(comps.back().right - comps.front().left + 1) / columns;

    // Ajustement de la grille : centre = décalage + pas x (k + 0,5), k = numéro de la case.
    for (int iteration = 0; iteration < 4; ++iteration) {
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        int n = 0;
        for (const auto& c : comps) {
            const double k = std::clamp(std::round((c.center() - offset) / pitch - 0.5), 0.0, columns - 1.0);
            const double x = k + 0.5, y = c.center();
            sx += x, sy += y, sxx += x * x, sxy += x * y, ++n;
        }
        const double variance = n * sxx - sx * sx;
        if (variance <= 0) break;
        const double newPitch = (n * sxy - sx * sy) / variance;
        if (newPitch <= 0) break;
        pitch = newPitch;
        offset = (sy - pitch * sx) / n;
    }
    for (int k = 0; k < columns; ++k) {
        const int x0 = static_cast<int>(std::round(offset + k * pitch));
        const int x1 = static_cast<int>(std::round(offset + (k + 1) * pitch));
        cells.push_back(cv::Rect(x0, 0, std::max(1, x1 - x0), lineBinary.rows) & cv::Rect(0, 0, lineBinary.cols, lineBinary.rows));
    }
    return cells;
}

int estimateColumns(const cv::Mat& lineBinary, const std::vector<int>& candidates) {
    const auto comps = inkComponents(lineBinary);
    if (comps.size() < 3) return candidates.front();
    std::vector<double> gaps;
    for (std::size_t i = 1; i < comps.size(); ++i) gaps.push_back(comps[i].center() - comps[i - 1].center());
    std::nth_element(gaps.begin(), gaps.begin() + static_cast<long>(gaps.size() / 2), gaps.end());
    const double pitch = gaps[gaps.size() / 2];
    const double estimate = (comps.back().center() - comps.front().center()) / pitch + 1.0;
    return *std::min_element(candidates.begin(), candidates.end(), [&](int a, int b) {
        return std::abs(a - estimate) < std::abs(b - estimate);
    });
}

namespace {
const cv::HOGDescriptor& hog() {
    static const cv::HOGDescriptor descriptor(kGlyphSize, {12, 12}, {6, 6}, {6, 6}, 9);
    return descriptor;
}

std::vector<float> hogFeatures(const cv::Mat& cellBinary) {
    std::vector<float> values;
    hog().compute(normalizeGlyph(cellBinary), values);
    return values;
}

bool hasInk(const cv::Mat& cellBinary) { return cv::countNonZero(cellBinary < 128) > 0; }
}  // namespace

cv::Mat normalizeGlyph(const cv::Mat& cellBinary) {
    // On garde l'encre dont le centre est dans la case (les bords des voisins débordent souvent).
    cv::Mat ink = cellBinary < 128, labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(ink, labels, stats, centroids, 8);
    cv::Mat keep = cv::Mat::zeros(ink.size(), CV_8U);
    for (int i = 1; i < n; ++i) {
        const double cx = centroids.at<double>(i, 0);
        if (stats.at<int>(i, cv::CC_STAT_AREA) < 4 || cx < ink.cols * 0.15 || cx > ink.cols * 0.85) continue;
        keep |= labels == i;
    }
    cv::Mat out(kGlyphSize, CV_8U, cv::Scalar(0));
    const cv::Rect box = cv::boundingRect(keep);
    if (box.area() == 0) return out;
    // Mise à l'échelle sans déformation, centrée. La hauteur relative est conservée en partie :
    // un « < » reste plus petit qu'une lettre.
    const double scale = std::min((kGlyphSize.width - 4.0) / box.width,
                                  (kGlyphSize.height - 4.0) / std::max(box.height, ink.rows * 2 / 3));
    cv::Mat resized;
    cv::resize(keep(box), resized, cv::Size(), scale, scale, cv::INTER_AREA);
    resized = resized(cv::Rect(0, 0, std::min(resized.cols, kGlyphSize.width), std::min(resized.rows, kGlyphSize.height)));
    const int x = (kGlyphSize.width - resized.cols) / 2, y = (kGlyphSize.height - resized.rows) / 2;
    resized.copyTo(out(cv::Rect(x, y, resized.cols, resized.rows)));
    return out;
}

GlyphDataset generateGlyphDataset(const std::string& fontPath, std::uint32_t seed, int samplesPerClass) {
    auto font = cv::freetype::createFreeType2();
    try {
        font->loadFontData(fontPath, 0);
    } catch (const cv::Exception&) {
        throw std::runtime_error("police introuvable : " + fontPath);
    }
    std::mt19937 rng(seed);
    auto uniform = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    auto pick = [&] { return kMrzAlphabet[std::uniform_int_distribution<std::size_t>(0, kMrzAlphabet.size() - 1)(rng)]; };

    GlyphDataset dataset;
    for (std::size_t label = 0; label < kMrzAlphabet.size(); ++label) {
        for (int s = 0; s < samplesPerClass; ++s) {
            // Le caractère est rendu entre deux voisins tirés au hasard : la case réelle contient
            // souvent un bout de ses voisins.
            const int height = static_cast<int>(uniform(36, 60));
            const std::string text{pick(), kMrzAlphabet[label], pick()};
            const double pitch = font->getTextSize("<<<<<<<<<<", height, -1, nullptr).width / 10.0;
            cv::Mat color(static_cast<int>(height * 1.7), static_cast<int>(pitch * 3 + 20), CV_8UC3, cv::Scalar::all(255));
            font->putText(color, text, {10, static_cast<int>(height * 0.25)}, height, cv::Scalar::all(0), -1, cv::LINE_AA, false);
            cv::Mat canvas;
            cv::cvtColor(color, canvas, cv::COLOR_BGR2GRAY);

            // Déformations : inclinaison, flou, épaisseur du trait, basse résolution, bruit.
            const cv::Point2f center(static_cast<float>(canvas.cols) / 2.f, static_cast<float>(canvas.rows) / 2.f);
            cv::Mat affine = cv::getRotationMatrix2D(center, uniform(-2.5, 2.5), uniform(0.95, 1.05));
            affine.at<double>(0, 1) += uniform(-0.12, 0.12);
            cv::warpAffine(canvas, canvas, affine, canvas.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(255));
            const int thickness = std::uniform_int_distribution<int>(-1, 1)(rng);
            if (thickness < 0) cv::dilate(canvas, canvas, cv::Mat());  // trait plus fin (encre noire)
            if (thickness > 0) cv::erode(canvas, canvas, cv::Mat());   // trait plus épais
            const double shrink = uniform(0.35, 1.0);
            cv::Mat low;
            cv::resize(canvas, low, cv::Size(), shrink, shrink, cv::INTER_AREA);
            cv::GaussianBlur(low, low, cv::Size(0, 0), uniform(0.3, 1.4));
            cv::Mat noise(low.size(), CV_16S);
            cv::RNG(rng()).fill(noise, cv::RNG::NORMAL, 0, uniform(2, 18));
            low.convertTo(low, CV_16S);
            low += noise;
            low.convertTo(low, CV_8U);
            cv::resize(low, canvas, canvas.size(), 0, 0, cv::INTER_CUBIC);
            cv::threshold(canvas, canvas, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

            // Case du caractère central, bornes légèrement décalées comme après une segmentation imparfaite.
            const double x0 = 10 + pitch + uniform(-0.15, 0.15) * pitch;
            const double x1 = 10 + 2 * pitch + uniform(-0.15, 0.15) * pitch;
            const cv::Rect cell(static_cast<int>(x0), 0, static_cast<int>(x1 - x0), canvas.rows);
            dataset.cells.push_back(canvas(cell & cv::Rect(0, 0, canvas.cols, canvas.rows)).clone());
            dataset.labels.push_back(static_cast<int>(label));
        }
    }
    return dataset;
}

void writeGlyphDataset(const GlyphDataset& dataset, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("impossible d'écrire " + path);
    auto u32 = [&](std::uint32_t v) {
        const unsigned char bytes[4] = {static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8),
                                        static_cast<unsigned char>(v >> 16), static_cast<unsigned char>(v >> 24)};
        out.write(reinterpret_cast<const char*>(bytes), 4);
    };
    out.write("CSGL", 4);
    u32(static_cast<std::uint32_t>(dataset.cells.size()));
    u32(static_cast<std::uint32_t>(kGlyphSize.height));
    u32(static_cast<std::uint32_t>(kGlyphSize.width));
    for (const auto& cell : dataset.cells) {
        const cv::Mat glyph = normalizeGlyph(cell);
        for (int y = 0; y < glyph.rows; ++y) out.write(reinterpret_cast<const char*>(glyph.ptr(y)), glyph.cols);
    }
    for (int label : dataset.labels) out.put(static_cast<char>(label));
}

// ---------- HOG + SVM ----------

std::unique_ptr<SvmGlyphRecognizer> SvmGlyphRecognizer::train(const std::string& fontPath, std::uint32_t seed,
                                                              int samplesPerClass) {
    const auto dataset = generateGlyphDataset(fontPath, seed, samplesPerClass);
    cv::Mat samples, labels;
    for (std::size_t i = 0; i < dataset.cells.size(); ++i) {
        const auto f = hogFeatures(dataset.cells[i]);
        samples.push_back(cv::Mat(f, true).reshape(1, 1));
        labels.push_back(dataset.labels[i]);
    }
    auto recognizer = std::make_unique<SvmGlyphRecognizer>();
    recognizer->svm_ = cv::ml::SVM::create();
    recognizer->svm_->setType(cv::ml::SVM::C_SVC);
    recognizer->svm_->setKernel(cv::ml::SVM::RBF);
    recognizer->svm_->setC(10);
    recognizer->svm_->setGamma(0.1);
    recognizer->svm_->train(samples, cv::ml::ROW_SAMPLE, labels);
    return recognizer;
}

std::unique_ptr<SvmGlyphRecognizer> SvmGlyphRecognizer::load(const std::string& path) {
    auto recognizer = std::make_unique<SvmGlyphRecognizer>();
    recognizer->svm_ = cv::ml::SVM::load(path);
    return recognizer;
}

void SvmGlyphRecognizer::save(const std::string& path) const { svm_->save(path); }

std::vector<GlyphPrediction> SvmGlyphRecognizer::classify(const std::vector<cv::Mat>& cells) const {
    std::vector<GlyphPrediction> out;
    out.reserve(cells.size());
    for (const auto& cell : cells) {
        if (!hasInk(cell)) {
            out.push_back({'<', 0.f});
            continue;
        }
        const auto f = hogFeatures(cell);
        const float label = svm_->predict(cv::Mat(f, true).reshape(1, 1));
        const auto index = static_cast<std::size_t>(
            std::clamp(static_cast<int>(label), 0, static_cast<int>(kMrzAlphabet.size()) - 1));
        out.push_back({kMrzAlphabet[index], 1.f});
    }
    return out;
}

// ---------- CNN (ONNX, cv::dnn) ----------

CnnGlyphRecognizer::CnnGlyphRecognizer(const std::string& onnxPath) {
    try {
        net_ = cv::dnn::readNetFromONNX(onnxPath);
    } catch (const cv::Exception& e) {
        throw std::runtime_error("modèle CNN illisible : " + onnxPath + " (" + e.what() + ")");
    }
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

std::vector<GlyphPrediction> CnnGlyphRecognizer::classify(const std::vector<cv::Mat>& cells) const {
    std::vector<GlyphPrediction> out(cells.size(), GlyphPrediction{'<', 0.f});
    std::vector<cv::Mat> glyphs;
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        if (!hasInk(cells[i])) continue;
        glyphs.push_back(normalizeGlyph(cells[i]));
        indices.push_back(i);
    }
    if (glyphs.empty()) return out;
    // Lot N x 1 x 36 x 24, valeurs dans [0, 1] comme à l'entraînement.
    const cv::Mat blob = cv::dnn::blobFromImages(glyphs, 1.0 / 255.0);
    net_.setInput(blob);
    const cv::Mat logits = net_.forward().reshape(1, static_cast<int>(glyphs.size()));
    for (int r = 0; r < logits.rows; ++r) {
        const cv::Mat row = logits.row(r);
        double maxValue = 0;
        cv::Point maxLoc;
        cv::minMaxLoc(row, nullptr, &maxValue, nullptr, &maxLoc);
        cv::Mat expd;
        cv::exp(row - maxValue, expd);  // softmax numériquement stable
        const auto probability = static_cast<float>(1.0 / cv::sum(expd)[0]);
        out[indices[static_cast<std::size_t>(r)]] = {kMrzAlphabet[static_cast<std::size_t>(maxLoc.x)], probability};
    }
    return out;
}
}  // namespace cardsense
