// cardsense : lit la MRZ d'une carte d'identité photographiée et vérifie ses sommes de contrôle.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>

#include <opencv2/imgcodecs.hpp>

#include "cardsense/batch.hpp"
#include "cardsense/scanner.hpp"
#include "common.hpp"

namespace fs = std::filesystem;
using namespace cardsense;

namespace {
void usage() {
    std::cerr << "Utilisation :\n"
                 "  cardsense scan <image> [--json] [--debug <dossier>] [--strict] [--sans-viz]\n"
                 "                 [--moteur svm|cnn|tesseract] [--cnn <modele.onnx>] [--modele <svm.yml.gz>]\n"
                 "                 [--fonts <dossier assets>] [--tessdata <dossier>]\n"
                 "  cardsense lot <dossier> [--threads N] [--sortie resultats.jsonl]   (traitement parallèle)\n"
                 "  cardsense parse <ligne1> <ligne2> [<ligne3>] [--strict]\n"
                 "  cardsense entrainer [--modele <fichier>] [--fonts <dossier>]   (classifieur HOG/SVM)\n"
                 "  cardsense glyphes <fichier.bin> [--graine N] [--par-classe N]  (données d'entraînement du CNN)\n\n"
                 "Codes de sortie : 0 MRZ valide, 2 MRZ lue mais non valide, 1 erreur.\n";
}

void printDocument(const mrz::Document& d) {
    std::cout << "Format            : " << mrz::toString(d.format) << '\n'
              << "Type / État       : " << d.documentCode << " / " << d.issuingState << '\n'
              << "N° de document    : " << d.documentNumber << '\n'
              << "Nom               : " << d.surname << '\n'
              << "Prénoms           : " << d.givenNames << '\n'
              << "Nationalité       : " << d.nationality << '\n'
              << "Sexe              : " << d.sex << '\n'
              << "Naissance         : " << (d.birthDate ? d.birthDate->iso() : "invalide") << '\n'
              << "Expiration        : " << (d.expiryDate ? d.expiryDate->iso() : "invalide")
              << (d.expiredOn(mrz::today()) ? "  (document expiré)" : "") << '\n'
              << "Sommes de contrôle:\n";
    for (const auto& c : d.checks)
        std::cout << "  " << (c.ok() ? "[ok]  " : "[FAUX]") << ' ' << c.field << " (lu " << c.read << ", attendu "
                  << c.expected << ")\n";
    for (const auto& c : d.corrections)
        std::cout << "  correction ligne " << c.line + 1 << " col. " << c.column + 1 << " : " << c.from << " -> "
                  << c.to << " (" << c.reason << ")\n";
    for (const auto& w : d.warnings) std::cout << "  attention : " << w << '\n';
}

int exitCode(const std::optional<mrz::Document>& d) { return d ? (d->valid() ? 0 : 2) : 1; }
}  // namespace

int main(int argc, char** argv) try {
    cli::ensureOpenMpLimit(argv);
    cli::Args args(argc, argv);
    const bool json = args.flag("--json");
    const auto debugDir = args.option("--debug");
    const auto output = args.option("--sortie");
    const int threads = std::stoi(args.option("--threads", std::to_string(std::max(1u, std::thread::hardware_concurrency()))));
    const std::string seed = args.option("--graine", "1");
    const std::string perClass = args.option("--par-classe", "400");
    const std::string fonts = cli::fontDirectory(args);
    const ScanOptions options = cli::scanOptions(args, fonts);
    const auto& rest = args.positional();
    if (!rest.empty() && (rest[0] == "--help" || rest[0] == "-h" || rest[0] == "aide")) {
        usage();
        return 0;
    }
    if (rest.empty()) {
        usage();
        return 1;
    }

    if (rest[0] == "parse" && rest.size() >= 3) {
        auto result = mrz::parse({rest.begin() + 1, rest.end()}, options.parse);
        if (!result) {
            std::cerr << result.error->message << '\n';
            return 1;
        }
        if (json) std::cout << toJson(*result.document).dump(2) << '\n';
        else printDocument(*result.document);
        return exitCode(result.document);
    }

    if (rest[0] == "glyphes" && rest.size() == 2) {
        // Export des glyphes synthétiques pour l'entraînement du CNN (training/train_cnn.py).
        const auto dataset = generateGlyphDataset(options.mrzFontPath, static_cast<std::uint32_t>(std::stoul(seed)),
                                                  std::stoi(perClass));
        writeGlyphDataset(dataset, rest[1]);
        std::cout << dataset.cells.size() << " glyphes écrits dans " << rest[1] << '\n';
        return 0;
    }

    if (rest[0] == "entrainer") {
        std::cout << "Entraînement du classifieur HOG/SVM sur " << options.mrzFontPath << " ...\n";
        const auto classifier = SvmGlyphRecognizer::train(options.mrzFontPath);
        fs::create_directories(fs::path(options.glyphModelPath).parent_path());
        classifier->save(options.glyphModelPath);
        std::cout << "Modèle enregistré : " << options.glyphModelPath << '\n';
        return 0;
    }

    if (rest[0] == "lot" && rest.size() == 2) {
        // Traitement d'un dossier en parallèle ; une ligne JSON par image (JSON Lines).
        const auto images = listImages(rest[1]);
        std::ofstream file;
        if (output) file.open(*output);
        std::ostream& out = output ? file : std::cout;
        const auto summary = processBatch(images, options, threads, [&](const BatchItem& item) {
            out << item.result.dump() << '\n';
        });
        std::cerr << summary.images << " images, " << summary.succeeded << " MRZ valides, " << summary.threads
                  << " threads, " << std::fixed << std::setprecision(2) << summary.seconds << " s ("
                  << summary.imagesPerSecond() << " images/s)\n";
        return 0;
    }

    if (rest[0] != "scan" || rest.size() != 2) {
        usage();
        return 1;
    }
    const cv::Mat image = cv::imread(rest[1], cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Image illisible : " << rest[1] << '\n';
        return 1;
    }
    Scanner scanner(options);
    DebugSink debug;
    const auto result = scanner.scan(image, debugDir ? &debug : nullptr);

    if (debugDir) {
        fs::create_directories(*debugDir);
        for (const auto& [name, img] : debug.images) cv::imwrite((fs::path(*debugDir) / (name + ".png")).string(), img);
    }
    if (json) {
        std::cout << toJson(result).dump(2) << '\n';
    } else {
        if (result.quality)
            for (const auto& issue : result.quality->issues) std::cout << "Qualité : " << issue << '\n';
        if (result.document) printDocument(*result.document);
        if (result.visual) {
            std::cout << "Zone visuelle (texte imprimé) :\n";
            for (const auto& f : result.visual->fields)
                std::cout << "  " << f.field << " : " << toString(f.status) << " (imprimé « " << f.printed << " »)\n";
        }
        if (!result.error.empty()) std::cout << "Erreur : " << result.error << '\n';
        std::cout << "Moteur OCR : " << result.engineUsed << " | MRZ " << (result.success() ? "VALIDE" : "NON VALIDE")
                  << " | " << static_cast<int>(result.timings.totalMs) << " ms\n";
    }
    return result.success() ? 0 : exitCode(result.document) == 1 ? 1 : 2;
} catch (const std::exception& e) {
    std::cerr << "Erreur : " << e.what() << '\n';
    return 1;
}
