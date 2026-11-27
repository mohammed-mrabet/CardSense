// Chaîne complète : photo -> carte redressée -> contrôle qualité -> MRZ -> champs validés.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "cardsense/glyphs.hpp"
#include "cardsense/mrz.hpp"
#include "cardsense/visual_zone.hpp"
#include "cardsense/vision.hpp"

namespace cardsense {

struct OcrOptions {
    std::string tessdataPath;    // vide : emplacement par défaut de Tesseract (ou TESSDATA_PREFIX)
    std::string language = "eng";
    int targetLineHeight = 48;   // hauteur des lignes envoyées à Tesseract, en pixels
    bool binarize = true;        // seuillage d'Otsu avant l'OCR (sinon niveaux de gris normalisés)
};

// Reconnaissance d'une ligne MRZ avec l'API C++ de Tesseract (moteur LSTM),
// limitée à l'alphabet MRZ : A-Z, 0-9 et « < ».
class MrzOcr {
public:
    explicit MrzOcr(const OcrOptions& options = {});
    ~MrzOcr();
    MrzOcr(const MrzOcr&) = delete;
    MrzOcr& operator=(const MrzOcr&) = delete;

    // Caractère reconnu et position horizontale de son centre dans l'image préparée.
    struct Symbol {
        char character = '<';
        float center = 0.f;
        float confidence = 0.f;
    };
    struct Reading {
        std::string text;               // texte brut renvoyé par Tesseract
        double confidence = 0.0;
        std::vector<Symbol> symbols;
        int inkLeft = 0, inkRight = 0;  // étendue horizontale de l'encre dans l'image préparée
        cv::Mat prepared;
    };

    // Image en niveaux de gris d'une seule ligne de texte.
    Reading read(const cv::Mat& lineGray);
    std::string readLine(const cv::Mat& lineGray, double* confidence = nullptr);
    // Reconnaît un seul caractère (case de la grille restée vide après la lecture de la ligne).
    std::optional<char> readCell(const cv::Mat& cellBinary);
    // Prétraitement appliqué avant l'OCR (exposé pour les images de debug).
    cv::Mat prepare(const cv::Mat& lineGray) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    OcrOptions options_;
};

// La MRZ est imprimée en chasse fixe : chaque caractère occupe une case de même largeur.
// Tesseract « avale » souvent des « < » dans les longues suites de remplissage ; en replaçant
// chaque caractère reconnu dans sa case d'après sa position, les cases vides réapparaissent
// et sont relues une par une. `columns` vaut 30 (TD1), 36 (TD2) ou 44 (TD3).
std::string alignToGrid(const MrzOcr::Reading& reading, int columns, MrzOcr* ocr = nullptr);
// Choisit le nombre de colonnes (36 ou 44) qui explique le mieux la position des caractères.
int bestColumnCount(const MrzOcr::Reading& reading, const std::vector<int>& candidates);

enum class OcrEngine {
    Cnn,        // découpage en cases + réseau convolutif (ONNX, cv::dnn)
    Svm,        // découpage en cases + HOG/SVM entraîné au premier lancement
    Tesseract,  // Tesseract (LSTM) puis replacement des caractères dans la grille
};

std::string_view toString(OcrEngine engine);

struct ScanOptions {
    DetectorOptions detector;
    OcrEngine engine = OcrEngine::Svm;  // le plus précis sur le benchmark ; Cnn est 2 à 3 fois plus rapide
    std::string cnnModelPath = "assets/models/mrz_glyphes_cnn.onnx";
    std::string mrzFontPath = "assets/DejaVuSansMono.ttf";  // police de la MRZ (OCR-B sur un vrai document)
    std::string glyphModelPath;  // modèle HOG/SVM : chargé s'il existe, sinon entraîné puis enregistré ici
    // Comparer la MRZ aux champs imprimés au recto (zone visuelle) : nom, numéro, dates.
    bool crossCheckVisualZone = true;
    std::string visualTemplatePath = "assets/templates/uto_carte_identite.json";
    QualityThresholds quality;
    OcrOptions ocr;
    mrz::ParseOptions parse;
    // Si aucune carte n'est trouvée, chercher la MRZ dans l'image entière (scan déjà recadré).
    bool fallbackToFullImage = true;
};

struct StageTimings {
    double detectMs = 0, warpMs = 0, qualityMs = 0, locateMs = 0, ocrMs = 0, parseMs = 0, visualMs = 0, totalMs = 0;
};

struct OcrLine {
    std::string grid;       // lecture case par case (CNN ou HOG/SVM)
    float minConfidence = 1.f;  // plus faible probabilité d'un caractère de la ligne (CNN)
    std::string tesseract;  // lecture brute de Tesseract
    std::string aligned;    // Tesseract après replacement dans la grille
    double confidence = 0.0;
};

struct ScanResult {
    std::optional<Detection> detection;
    bool usedFullImage = false;
    std::optional<QualityReport> quality;
    std::optional<MrzRegion> mrzRegion;
    std::vector<OcrLine> ocrLines;
    std::optional<mrz::Document> document;
    std::optional<VisualCheck> visual;  // contrôle croisé avec la zone visuelle (si un modèle s'applique)
    std::string engineUsed;  // moteur dont la lecture a été retenue
    std::string error;  // vide si la MRZ a été lue
    StageTimings timings;
    cv::Mat card;       // carte redressée (et retournée si besoin)

    bool success() const { return document.has_value() && document->valid() && (!visual || visual->consistent()); }
};

class Scanner {
public:
    explicit Scanner(ScanOptions options = {});
    ScanResult scan(const cv::Mat& bgr, DebugSink* debug = nullptr);

private:
    ScanOptions options_;
    MrzOcr ocr_;
    std::unique_ptr<GlyphRecognizer> glyphs_;
    std::optional<VisualTemplate> template_;
    std::unique_ptr<VisualZoneReader> visualReader_;
};

// Représentation JSON d'un résultat (sortie de la CLI).
nlohmann::json toJson(const ScanResult& result);
nlohmann::json toJson(const mrz::Document& document);

}  // namespace cardsense
