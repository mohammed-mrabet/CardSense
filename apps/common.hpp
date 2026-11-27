// Petits utilitaires partagés par les programmes en ligne de commande.
#pragma once

#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "cardsense/scanner.hpp"

namespace cardsense::cli {

class Args {
public:
    Args(int argc, char** argv) : args_(argv + 1, argv + argc) {}

    bool flag(const std::string& name) {
        for (auto it = args_.begin(); it != args_.end(); ++it)
            if (*it == name) {
                args_.erase(it);
                return true;
            }
        return false;
    }

    std::optional<std::string> option(const std::string& name) {
        for (auto it = args_.begin(); it != args_.end(); ++it)
            if (*it == name && it + 1 != args_.end()) {
                std::string value = *(it + 1);
                args_.erase(it, it + 2);
                return value;
            }
        return std::nullopt;
    }

    std::string option(const std::string& name, const std::string& fallback) { return option(name).value_or(fallback); }

    const std::vector<std::string>& positional() const { return args_; }

private:
    std::vector<std::string> args_;
};

// Dossier des polices : option, variable d'environnement, puis emplacements habituels.
inline std::string fontDirectory(Args& args) {
    if (auto dir = args.option("--fonts")) return *dir;
    if (const char* env = std::getenv("CARDSENSE_FONTS")) return env;
    for (const char* candidate : {"assets", "../assets", "/usr/share/cardsense/fonts"})
        if (std::filesystem::exists(std::filesystem::path(candidate) / "DejaVuSansMono.ttf")) return candidate;
    return "assets";
}

// Emplacement du modèle de glyphes mis en cache (entraîné au premier lancement, ~5 s).
inline std::string defaultModelPath() {
    namespace fs = std::filesystem;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME")) return (fs::path(xdg) / "cardsense" / "glyphes-v1.yml.gz").string();
    if (const char* home = std::getenv("HOME")) return (fs::path(home) / ".cache" / "cardsense" / "glyphes-v1.yml.gz").string();
    return "glyphes-v1.yml.gz";
}

// Tesseract (et OpenCV) sont compilés avec OpenMP sous Ubuntu. Sur de petites images (une ligne
// de MRZ, un champ imprimé), les threads OpenMP coûtent plus qu'ils ne rapportent : mesuré deux fois
// plus lent (voir README). OMP_THREAD_LIMIT n'est lu qu'au chargement de libgomp, avant main() :
// si la variable n'est pas définie, le programme se relance une fois avec OMP_THREAD_LIMIT=1.
// L'utilisateur garde la main : une valeur déjà définie est respectée.
inline void ensureOpenMpLimit(char** argv) {
    if (std::getenv("OMP_THREAD_LIMIT") != nullptr) return;
    ::setenv("OMP_THREAD_LIMIT", "1", 1);
    ::execv("/proc/self/exe", argv);  // ne revient qu'en cas d'échec : on continue alors sans limite
}

// Options de lecture communes à la CLI, au serveur et au benchmark :
// --moteur cnn|svm|tesseract, --cnn, --modele, --tessdata, --strict, --sans-viz, --fonts.
inline ScanOptions scanOptions(Args& args, const std::string& assets) {
    ScanOptions options;
    const std::string engine = args.option("--moteur", "svm");
    options.engine = engine == "tesseract" ? OcrEngine::Tesseract : engine == "svm" ? OcrEngine::Svm : OcrEngine::Cnn;
    options.cnnModelPath = args.option("--cnn", assets + "/models/mrz_glyphes_cnn.onnx");
    options.glyphModelPath = args.option("--modele", defaultModelPath());
    options.mrzFontPath = assets + "/DejaVuSansMono.ttf";
    options.visualTemplatePath = assets + "/templates/uto_carte_identite.json";
    options.crossCheckVisualZone = !args.flag("--sans-viz");
    options.parse.repairOcrErrors = !args.flag("--strict");
    if (auto tessdata = args.option("--tessdata")) options.ocr.tessdataPath = *tessdata;
    return options;
}

}  // namespace cardsense::cli
