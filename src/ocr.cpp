#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include <leptonica/allheaders.h>
#include <opencv2/imgproc.hpp>
#include <tesseract/baseapi.h>
#include <tesseract/resultiterator.h>

#include "cardsense/scanner.hpp"

namespace cardsense {

struct MrzOcr::Impl {
    tesseract::TessBaseAPI api;
};

MrzOcr::MrzOcr(const OcrOptions& options) : impl_(std::make_unique<Impl>()), options_(options) {
    // Les dictionnaires de mots n'ont pas de sens pour une MRZ : on les désactive dès l'initialisation.
    std::vector<std::string> names{"load_system_dawg", "load_freq_dawg"};
    std::vector<std::string> values{"0", "0"};
    const char* path = options.tessdataPath.empty() ? nullptr : options.tessdataPath.c_str();
    if (impl_->api.Init(path, options.language.c_str(), tesseract::OEM_LSTM_ONLY, nullptr, 0, &names, &values,
                        false) != 0) {
        throw std::runtime_error("Impossible d'initialiser Tesseract (langue « " + options.language +
                                 " »). Vérifiez TESSDATA_PREFIX ou l'option --tessdata.");
    }
    impl_->api.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<");
    impl_->api.SetVariable("debug_file", "/dev/null");
}

MrzOcr::~MrzOcr() { impl_->api.End(); }

cv::Mat MrzOcr::prepare(const cv::Mat& lineGray) const {
    cv::Mat scaled;
    const double scale = static_cast<double>(options_.targetLineHeight) / std::max(1, lineGray.rows);
    cv::resize(lineGray, scaled, cv::Size(), scale, scale, scale > 1 ? cv::INTER_CUBIC : cv::INTER_AREA);
    // Texte noir sur fond blanc uniforme : le fond décoré de la carte (guilloches) est supprimé.
    cv::Mat binary;
    cv::GaussianBlur(scaled, scaled, cv::Size(3, 3), 0);
    if (options_.binarize) {
        cv::threshold(scaled, binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    } else {
        cv::normalize(scaled, binary, 0, 255, cv::NORM_MINMAX);
    }
    cv::copyMakeBorder(binary, binary, 12, 12, 16, 16, cv::BORDER_CONSTANT, cv::Scalar(255));
    return binary;
}

MrzOcr::Reading MrzOcr::read(const cv::Mat& lineGray) {
    Reading reading;
    reading.prepared = prepare(lineGray);
    const cv::Mat& image = reading.prepared;

    // Étendue de l'encre (colonnes contenant des pixels noirs).
    cv::Mat ink, columns;
    cv::threshold(image, ink, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::reduce(ink, columns, 0, cv::REDUCE_MIN);
    reading.inkLeft = 0;
    reading.inkRight = image.cols - 1;
    while (reading.inkLeft < image.cols - 1 && columns.at<uchar>(0, reading.inkLeft) > 0) ++reading.inkLeft;
    while (reading.inkRight > reading.inkLeft && columns.at<uchar>(0, reading.inkRight) > 0) --reading.inkRight;

    auto& api = impl_->api;
    api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
    api.SetImage(image.data, image.cols, image.rows, 1, static_cast<int>(image.step));
    api.SetSourceResolution(300);
    api.Recognize(nullptr);
    std::unique_ptr<char[]> text(api.GetUTF8Text());
    reading.text = text ? text.get() : "";
    while (!reading.text.empty() && (reading.text.back() == '\n' || reading.text.back() == ' ')) reading.text.pop_back();
    reading.confidence = api.MeanTextConf();

    std::unique_ptr<tesseract::ResultIterator> it(api.GetIterator());
    if (it) {
        do {
            std::unique_ptr<char[]> symbol(it->GetUTF8Text(tesseract::RIL_SYMBOL));
            int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
            if (!symbol || !it->BoundingBox(tesseract::RIL_SYMBOL, &x1, &y1, &x2, &y2)) continue;
            const char c = symbol.get()[0];
            if (c == '\0') continue;
            reading.symbols.push_back({c, (static_cast<float>(x1) + static_cast<float>(x2)) / 2.f,
                                       it->Confidence(tesseract::RIL_SYMBOL)});
        } while (it->Next(tesseract::RIL_SYMBOL));
    }
    return reading;
}

std::string MrzOcr::readLine(const cv::Mat& lineGray, double* confidence) {
    auto reading = read(lineGray);
    if (confidence) *confidence = reading.confidence;
    return reading.text;
}

std::optional<char> MrzOcr::readCell(const cv::Mat& cellBinary) {
    cv::Mat padded;
    cv::copyMakeBorder(cellBinary, padded, 10, 10, 14, 14, cv::BORDER_CONSTANT, cv::Scalar(255));
    auto& api = impl_->api;
    api.SetPageSegMode(tesseract::PSM_SINGLE_CHAR);
    api.SetImage(padded.data, padded.cols, padded.rows, 1, static_cast<int>(padded.step));
    api.SetSourceResolution(300);
    std::unique_ptr<char[]> text(api.GetUTF8Text());
    const int confidence = api.MeanTextConf();
    api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
    if (!text || text.get()[0] == '\0' || text.get()[0] == '\n' || confidence < 50) return std::nullopt;
    return text.get()[0];
}

namespace {
double gridResidual(const MrzOcr::Reading& r, int columns) {
    const double pitch = static_cast<double>(r.inkRight - r.inkLeft + 1) / columns;
    if (pitch <= 0 || r.symbols.empty()) return 1e9;
    double sum = 0.0;
    for (const auto& s : r.symbols) {
        const double position = (s.center - static_cast<double>(r.inkLeft)) / pitch - 0.5;  // 0 = centre de la 1re case
        sum += std::abs(position - std::round(position));
    }
    return sum / static_cast<double>(r.symbols.size());
}
}  // namespace

int bestColumnCount(const MrzOcr::Reading& reading, const std::vector<int>& candidates) {
    int best = candidates.front();
    double bestResidual = 1e18;
    for (int c : candidates) {
        // On pénalise un nombre de colonnes inférieur au nombre de caractères lus.
        const double residual = gridResidual(reading, c) + (static_cast<int>(reading.symbols.size()) > c ? 1.0 : 0.0);
        if (residual < bestResidual) {
            bestResidual = residual;
            best = c;
        }
    }
    return best;
}

std::string alignToGrid(const MrzOcr::Reading& r, int columns, MrzOcr* ocr) {
    const double pitch = static_cast<double>(r.inkRight - r.inkLeft + 1) / columns;
    if (pitch <= 0 || r.symbols.empty()) return mrz::normalizeLine(r.text);

    // Alignement par programmation dynamique entre la suite des caractères lus (dans l'ordre)
    // et les cases de la grille. Les boîtes renvoyées par le moteur LSTM sont imprécises
    // (± une demi-case) : on cherche l'affectation ordonnée qui minimise l'écart total,
    // plutôt que de placer chaque caractère indépendamment (ce qui inverse ou décale des caractères).
    const auto& sym = r.symbols;
    const int m = static_cast<int>(sym.size());
    const int n = columns;
    constexpr double kSkipCell = 0.7;     // case sans caractère lu (souvent un « < » avalé)
    constexpr double kDropSymbol = 1.2;   // caractère lu en trop
    constexpr double kInf = 1e18;
    std::vector<std::vector<double>> cost(static_cast<std::size_t>(m + 1), std::vector<double>(static_cast<std::size_t>(n + 1), kInf));
    std::vector<std::vector<char>> move(static_cast<std::size_t>(m + 1), std::vector<char>(static_cast<std::size_t>(n + 1), 0));
    auto at = [](auto& table, int i, int j) -> auto& { return table[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]; };
    at(cost, 0, 0) = 0;
    for (int i = 0; i <= m; ++i) {
        for (int j = 0; j <= n; ++j) {
            if (i == 0 && j == 0) continue;
            double best = kInf;
            char how = 0;
            if (i > 0 && j > 0) {
                const double position = (sym[static_cast<std::size_t>(i - 1)].center - static_cast<double>(r.inkLeft)) / pitch;
                const double c = at(cost, i - 1, j - 1) + std::min(3.0, std::abs(position - (j - 0.5)));
                if (c < best) best = c, how = 'A';
            }
            if (j > 0 && at(cost, i, j - 1) + kSkipCell < best) best = at(cost, i, j - 1) + kSkipCell, how = 'S';
            if (i > 0 && at(cost, i - 1, j) + kDropSymbol < best) best = at(cost, i - 1, j) + kDropSymbol, how = 'D';
            at(cost, i, j) = best;
            at(move, i, j) = how;
        }
    }
    std::vector<std::optional<char>> cells(static_cast<std::size_t>(n));
    for (int i = m, j = n; i > 0 || j > 0;) {
        const char how = at(move, i, j);
        if (how == 'A') {
            cells[static_cast<std::size_t>(j - 1)] = sym[static_cast<std::size_t>(i - 1)].character;
            --i, --j;
        } else if (how == 'S') {
            --j;
        } else {
            --i;
        }
    }

    std::string out;
    for (int col = 0; col < n; ++col) {
        if (const auto& cell = cells[static_cast<std::size_t>(col)]) {
            out.push_back(*cell);
            continue;
        }
        // Case vide : relecture du seul caractère, sinon caractère de remplissage.
        char fallback = '<';
        if (ocr) {
            const int x0 = std::max(0, static_cast<int>(r.inkLeft + col * pitch - pitch * 0.1));
            const int x1 = std::min(r.prepared.cols, static_cast<int>(r.inkLeft + (col + 1) * pitch + pitch * 0.1));
            const cv::Mat cell = r.prepared(cv::Range::all(), cv::Range(x0, std::max(x0 + 1, x1)));
            if (cv::countNonZero(cell < 128) > 0)
                if (auto c = ocr->readCell(cell)) fallback = *c;
        }
        out.push_back(fallback);
    }
    return out;
}

}  // namespace cardsense
