// Contrôle croisé entre la MRZ et la zone d'inspection visuelle (VIZ), c'est-à-dire les champs
// imprimés en clair sur la carte. Le nom n'a pas de somme de contrôle dans la MRZ : le relire
// au recto est la seule façon de détecter (et souvent de corriger) une erreur d'OCR sur ce champ.
//
// La position des champs dépend du modèle de carte : elle est décrite dans un fichier JSON
// (assets/templates/), en pixels dans une carte redressée de taille de référence.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include "cardsense/mrz.hpp"

namespace cardsense {

struct VisualTemplate {
    std::string name;
    std::string documentCode;
    std::string issuingState;
    cv::Size reference;
    std::map<std::string, cv::Rect> fields;  // nom, prenoms, date_naissance, numero_document, date_expiration
    std::optional<cv::Rect> mrz;             // lignes de la MRZ dans la carte de référence (point d'ancrage)

    static VisualTemplate load(const std::string& path);
    bool appliesTo(const mrz::Document& document) const;
    // Rectangle d'un champ dans une carte redressée de taille `card`. Si la position réelle de la MRZ
    // est connue, elle sert d'ancrage : le redressement est souvent décalé de quelques pourcents
    // (bandeau perdu, coin imprécis), alors que la MRZ, elle, vient d'être localisée précisément.
    cv::Rect fieldIn(const std::string& field, cv::Size card, const std::optional<cv::Rect>& mrzFound = {}) const;
};

enum class VisualStatus { Match, Corrected, Mismatch, Unreadable };
std::string_view toString(VisualStatus status);

struct VisualField {
    std::string field;
    std::string mrz;      // valeur dans la MRZ (avant correction éventuelle)
    std::string printed;  // texte lu dans la zone visuelle
    VisualStatus status = VisualStatus::Unreadable;
    // Noms : pas de somme de contrôle dans la MRZ, une contradiction rend le document invalide.
    // Numéro et dates : déjà protégés par la MRZ, une contradiction est signalée sans bloquer
    // (elle vient le plus souvent d'une erreur de lecture du texte imprimé).
    bool blocking = false;
};

struct VisualCheck {
    std::string templateName;
    std::vector<VisualField> fields;
    // Aucune contradiction entre MRZ et zone visuelle (un champ illisible n'est pas une contradiction).
    bool consistent() const;
};

// Lecture des champs imprimés avec Tesseract (texte proportionnel, langue française pour les accents).
class VisualZoneReader {
public:
    explicit VisualZoneReader(const std::string& tessdataPath = "", const std::string& language = "fra");
    ~VisualZoneReader();
    VisualZoneReader(const VisualZoneReader&) = delete;
    VisualZoneReader& operator=(const VisualZoneReader&) = delete;

    std::string read(const cv::Mat& cardBgr, const cv::Rect& field, const std::string& whitelist = "",
                     int* confidence = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Compare la MRZ aux champs imprimés. Un nom qui ne diffère que d'un ou deux caractères (erreur
// d'OCR typique dans la MRZ, sans somme de contrôle) est corrigé d'après la zone visuelle et la
// correction est tracée dans `document.corrections` ; un écart plus important est une incohérence.
VisualCheck crossCheck(mrz::Document& document, const cv::Mat& cardBgr, const VisualTemplate& layout,
                       VisualZoneReader& reader, const std::optional<cv::Rect>& mrzFound = {});

// Distance d'édition (Levenshtein), exposée pour les tests.
int editDistance(const std::string& a, const std::string& b);

nlohmann::json toJson(const VisualCheck& check);

}  // namespace cardsense
