// OCR « grille » pour la MRZ : la MRZ est imprimée dans une police normalisée (OCR-B) à chasse
// fixe, chaque caractère occupe une case de même largeur. On découpe donc la ligne en cases,
// puis on classe chaque case. Deux classifieurs sont disponibles :
//   - HOG + SVM (module ml d'OpenCV), entraîné en C++ au premier lancement ;
//   - un petit réseau convolutif (CNN) entraîné avec JAX (training/train_cnn.py), exporté en ONNX
//     et exécuté en C++ avec cv::dnn.
// Les deux sont entraînés sur les mêmes glyphes générés à partir du fichier de police.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/ml.hpp>
#include <opencv2/objdetect.hpp>

namespace cardsense {

inline constexpr std::string_view kMrzAlphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<";
// Taille d'un glyphe normalisé (entrée du HOG et du CNN).
inline const cv::Size kGlyphSize{24, 36};

// Découpe une ligne binarisée (texte noir sur fond blanc) en `columns` cases.
// Le pas et le décalage de la grille sont ajustés par moindres carrés sur le centre
// des composantes connexes (chaque caractère MRZ est d'un seul tenant).
std::vector<cv::Rect> segmentCells(const cv::Mat& lineBinary, int columns);

// Estime le nombre de caractères d'une ligne (pour distinguer TD2 = 36 et TD3 = 44).
int estimateColumns(const cv::Mat& lineBinary, const std::vector<int>& candidates);

// Ramène une case (binaire, texte noir) à un glyphe 24 x 36 centré, encre blanche sur fond noir.
cv::Mat normalizeGlyph(const cv::Mat& cellBinary);

// Glyphes synthétiques : chaque caractère rendu entre deux voisins, avec des déformations
// aléatoires (inclinaison, flou, épaisseur du trait, basse résolution, bruit, case décalée).
struct GlyphDataset {
    std::vector<cv::Mat> cells;  // cases binaires, avant normalisation
    std::vector<int> labels;     // indice dans kMrzAlphabet
};
GlyphDataset generateGlyphDataset(const std::string& fontPath, std::uint32_t seed, int samplesPerClass);

// Écrit les glyphes normalisés dans un fichier binaire simple lu par training/train_cnn.py :
// "CSGL", puis N, hauteur, largeur (uint32 little-endian), N x H x W octets, N octets d'étiquettes.
void writeGlyphDataset(const GlyphDataset& dataset, const std::string& path);

struct GlyphPrediction {
    char character = '<';
    float confidence = 0.f;  // probabilité (CNN) ; 1 pour le SVM qui ne fournit pas de probabilité
};

class GlyphRecognizer {
public:
    virtual ~GlyphRecognizer() = default;
    virtual std::string_view name() const = 0;
    virtual std::vector<GlyphPrediction> classify(const std::vector<cv::Mat>& cells) const = 0;
};

class SvmGlyphRecognizer final : public GlyphRecognizer {
public:
    static std::unique_ptr<SvmGlyphRecognizer> train(const std::string& fontPath, std::uint32_t seed = 1,
                                                     int samplesPerClass = 160);
    static std::unique_ptr<SvmGlyphRecognizer> load(const std::string& path);
    void save(const std::string& path) const;

    std::string_view name() const override { return "svm"; }
    std::vector<GlyphPrediction> classify(const std::vector<cv::Mat>& cells) const override;

private:
    cv::Ptr<cv::ml::SVM> svm_;
};

class CnnGlyphRecognizer final : public GlyphRecognizer {
public:
    explicit CnnGlyphRecognizer(const std::string& onnxPath);
    std::string_view name() const override { return "cnn"; }
    // Toutes les cases d'une ligne passent dans le réseau en un seul lot.
    std::vector<GlyphPrediction> classify(const std::vector<cv::Mat>& cells) const override;

private:
    mutable cv::dnn::Net net_;  // forward() n'est pas const ; une instance par thread
};

}  // namespace cardsense
