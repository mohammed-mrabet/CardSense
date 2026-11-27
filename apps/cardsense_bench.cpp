// cardsense_bench : mesure la chaîne complète sur des cartes fictives générées à la volée
// (graine fixe => résultats reproductibles). Affiche un tableau Markdown.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "cardsense/batch.hpp"
#include "cardsense/scanner.hpp"
#include "cardsense/synth.hpp"
#include "common.hpp"

namespace fs = std::filesystem;
using namespace cardsense;

namespace {
struct Stats {
    int total = 0, detected = 0, mrzFound = 0, rawExact = 0, strictValid = 0, valid = 0, exact = 0,
        falseAccept = 0, qualityFlagged = 0, orientationOk = 0;
    std::vector<double> times;
    double charErrors = 0, chars = 0;

    void add(const Stats& o) {
        total += o.total; detected += o.detected; mrzFound += o.mrzFound; rawExact += o.rawExact;
        strictValid += o.strictValid; valid += o.valid; exact += o.exact; falseAccept += o.falseAccept;
        qualityFlagged += o.qualityFlagged; orientationOk += o.orientationOk;
        times.insert(times.end(), o.times.begin(), o.times.end());
        charErrors += o.charErrors; chars += o.chars;
    }
};

double percent(int n, int total) { return total ? 100.0 * n / total : 0.0; }

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double last = static_cast<double>(v.size() - 1);
    return v[static_cast<std::size_t>(std::min(last, p * last + 0.5))];
}

// Les coins détectés n'ont pas de « sens » : on accepte une rotation de 180° de l'ordre.
double cornerError(const Quad& found, const Quad& truth) {
    const Quad rotated{truth[2], truth[3], truth[0], truth[1]};
    return std::min(meanCornerDistance(found, truth), meanCornerDistance(found, rotated));
}

int distance(const std::string& a, const std::string& b) {
    std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) prev[j] = static_cast<int>(j);
    for (std::size_t i = 1; i <= a.size(); ++i) {
        cur[0] = static_cast<int>(i);
        for (std::size_t j = 1; j <= b.size(); ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1])});
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

std::string row(const std::string& name, const Stats& s) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(1);
    o << "| " << name << " | " << s.total << " | " << percent(s.detected, s.total) << " % | "
      << percent(s.orientationOk, s.total) << " % | " << percent(s.rawExact, s.total) << " % | "
      << (s.chars ? 100.0 * (1.0 - s.charErrors / s.chars) : 0.0) << " % | " << percent(s.strictValid, s.total)
      << " % | " << percent(s.valid, s.total) << " % | " << percent(s.exact, s.total) << " % | " << s.falseAccept
      << " | " << std::setprecision(0) << percentile(s.times, 0.5) << " / " << percentile(s.times, 0.95) << " ms |";
    return o.str();
}
}  // namespace

int main(int argc, char** argv) try {
    cli::ensureOpenMpLimit(argv);
    cli::Args args(argc, argv);
    const int perLevel = std::stoi(args.option("--count", "50"));
    const auto seed = static_cast<std::uint32_t>(std::stoul(args.option("--seed", "42")));
    const auto failures = args.option("--failures");
    const auto jsonOut = args.option("--json");
    const std::string fonts = cli::fontDirectory(args);
    CardSynthesizer synth(fonts, seed);
    ScanOptions options = cli::scanOptions(args, fonts);
    options.ocr.targetLineHeight = std::stoi(args.option("--line-height", "48"));
    const OcrEngine engine = options.engine;
    const auto throughput = args.option("--debit");  // ex. --debit 1,2,4
    Scanner scanner(options);
    mrz::ParseOptions strict;
    strict.repairOcrErrors = false;

    std::map<Difficulty, Stats> stats;
    nlohmann::json details = nlohmann::json::array();
    for (auto level : {Difficulty::Easy, Difficulty::Medium, Difficulty::Hard}) {
        for (int i = 0; i < perLevel; ++i) {
            const auto sample = synth.sample(level);
            const auto result = scanner.scan(sample.image);
            auto& s = stats[level];
            ++s.total;
            s.times.push_back(result.timings.totalMs);
            const double tolerance = 0.03 * cv::norm(sample.corners[1] - sample.corners[0]);
            const bool detected = result.detection && cornerError(result.detection->corners, sample.corners) < tolerance;
            s.detected += detected;
            s.mrzFound += result.mrzRegion.has_value();
            s.orientationOk += result.mrzRegion && result.mrzRegion->upsideDown == sample.upsideDown;
            if (result.quality && !result.quality->acceptable()) ++s.qualityFlagged;

            std::vector<std::string> raw;
            for (const auto& l : result.ocrLines) raw.push_back(engine == OcrEngine::Tesseract ? l.aligned : l.grid);
            s.rawExact += raw == sample.mrzLines;
            for (std::size_t k = 0; k < sample.mrzLines.size(); ++k) {
                s.chars += static_cast<double>(sample.mrzLines[k].size());
                s.charErrors += k < raw.size() ? distance(raw[k], sample.mrzLines[k])
                                               : static_cast<double>(sample.mrzLines[k].size());
            }
            const auto strictParse = mrz::parse(raw, strict);
            s.strictValid += strictParse && strictParse.document->valid();
            const bool valid = result.success();
            const bool exact = result.document && result.document->lines == sample.mrzLines;
            s.valid += valid;
            s.exact += exact;
            s.falseAccept += valid && !exact;

            details.push_back({{"difficulte", std::string(toString(level))}, {"index", i}, {"verite", sample.mrzLines},
                               {"ocr", raw}, {"final", result.document ? result.document->lines : std::vector<std::string>{}}, {"valide", valid}, {"exact", exact}, {"carte_trouvee", detected},
                               {"erreur", result.error},
                               {"zone_visuelle", result.visual ? toJson(*result.visual) : nlohmann::json(nullptr)}});
            if (failures && !exact) {
                fs::create_directories(*failures);
                std::ostringstream name;
                name << toString(level) << '_' << std::setw(3) << std::setfill('0') << i << ".jpg";
                cv::imwrite((fs::path(*failures) / name.str()).string(), sample.image);
            }
        }
    }

    Stats all;
    for (const auto& [_, s] : stats) all.add(s);
    if (throughput) {
        // Débit : les mêmes images traitées avec 1, 2, 4... threads (un Scanner par thread).
        std::vector<cv::Mat> images;
        for (auto level : {Difficulty::Easy, Difficulty::Medium, Difficulty::Hard})
            for (int i = 0; i < perLevel; ++i) images.push_back(synth.sample(level).image);
        std::cout << "Débit sur " << images.size() << " photos fictives (" << std::thread::hardware_concurrency()
                  << " cœurs logiques), moteur " << toString(engine) << "\n\n| Threads | Images/s | Accélération | MRZ valides |\n|---|---|---|---|\n";
        double reference = 0;
        std::stringstream list(*throughput);
        for (std::string item; std::getline(list, item, ',');) {
            const auto summary = processImages(images, options, std::stoi(item));
            if (reference == 0) reference = summary.imagesPerSecond();
            std::cout << "| " << summary.threads << " | " << std::fixed << std::setprecision(1) << summary.imagesPerSecond()
                      << " | x" << std::setprecision(2) << summary.imagesPerSecond() / reference << " | " << summary.succeeded
                      << " / " << summary.images << " |\n";
        }
        return 0;
    }

    std::cout << "Cartes fictives générées (graine " << seed << ", " << perLevel << " par niveau), moteur OCR : "
              << toString(engine) << (options.crossCheckVisualZone ? ", contrôle de la zone visuelle activé" : ", sans contrôle de la zone visuelle")
              << "\n\n"
              << "| Niveau | Images | Carte détectée | Sens correct | OCR exact (avant correction) | Caractères OCR justes "
                 "| Contrôles OK sans correction | Contrôles OK avec correction | MRZ exacte | Faux positifs | "
                 "Temps médian / p95 |\n"
              << "|---|---|---|---|---|---|---|---|---|---|---|\n";
    for (const auto& [level, s] : stats) std::cout << row(std::string(toString(level)), s) << '\n';
    std::cout << row("**total**", all) << '\n';
    if (jsonOut) std::ofstream(*jsonOut) << details.dump(1) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Erreur : " << e.what() << '\n';
    return 1;
}
