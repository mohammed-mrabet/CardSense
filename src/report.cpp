#include "cardsense/scanner.hpp"

namespace cardsense {
namespace {
nlohmann::json round2(double v) { return std::round(v * 100.0) / 100.0; }
}  // namespace

nlohmann::json toJson(const mrz::Document& d) {
    nlohmann::json checks = nlohmann::json::array();
    for (const auto& c : d.checks)
        checks.push_back({{"champ", c.field}, {"lu", std::string(1, c.read)}, {"attendu", std::string(1, c.expected)},
                          {"valide", c.ok()}});
    nlohmann::json corrections = nlohmann::json::array();
    for (const auto& c : d.corrections)
        corrections.push_back({{"ligne", c.line + 1}, {"colonne", c.column + 1}, {"avant", std::string(1, c.from)},
                               {"apres", std::string(1, c.to)}, {"raison", c.reason}});
    return {
        {"format", std::string(mrz::toString(d.format))},
        {"lignes", d.lines},
        {"type_document", d.documentCode},
        {"etat_emetteur", d.issuingState},
        {"numero_document", d.documentNumber},
        {"nom", d.surname},
        {"prenoms", d.givenNames},
        {"nationalite", d.nationality},
        {"sexe", std::string(1, d.sex)},
        {"date_naissance", d.birthDate ? nlohmann::json(d.birthDate->iso()) : nlohmann::json(nullptr)},
        {"date_expiration", d.expiryDate ? nlohmann::json(d.expiryDate->iso()) : nlohmann::json(nullptr)},
        {"donnees_facultatives", {d.optionalData1, d.optionalData2}},
        {"controles", checks},
        {"controles_valides", d.checksValid()},
        {"valide", d.valid()},
        {"expire", d.expiredOn(mrz::today())},
        {"corrections_ocr", corrections},
        {"avertissements", d.warnings},
    };
}

nlohmann::json toJson(const ScanResult& r) {
    nlohmann::json j;
    j["succes"] = r.success();
    j["erreur"] = r.error.empty() ? nlohmann::json(nullptr) : nlohmann::json(r.error);
    if (r.detection) {
        nlohmann::json corners = nlohmann::json::array();
        for (const auto& p : r.detection->corners) corners.push_back({round2(p.x), round2(p.y)});
        j["carte"] = {{"coins", corners}, {"score", round2(r.detection->score)}, {"methode", r.detection->method}};
    } else {
        j["carte"] = r.usedFullImage ? nlohmann::json{{"methode", "image entière"}} : nlohmann::json(nullptr);
    }
    if (r.quality) {
        j["qualite"] = {{"nettete", round2(r.quality->sharpness)},
                        {"reflet_pourcentage", round2(r.quality->glareRatio * 100)},
                        {"luminosite", round2(r.quality->brightness)},
                        {"contraste", round2(r.quality->contrast)},
                        {"largeur_carte_px", round2(r.quality->cardWidthPx)},
                        {"acceptable", r.quality->acceptable()},
                        {"problemes", r.quality->issues}};
    }
    if (r.mrzRegion) j["carte_retournee"] = r.mrzRegion->upsideDown;
    nlohmann::json ocr = nlohmann::json::array();
    for (const auto& l : r.ocrLines) ocr.push_back({{"grille", l.grid}, {"tesseract", l.tesseract}, {"tesseract_aligne", l.aligned}, {"confiance_tesseract", round2(l.confidence)}});
    j["ocr_brut"] = ocr;
    j["moteur_retenu"] = r.engineUsed;
    j["mrz"] = r.document ? toJson(*r.document) : nlohmann::json(nullptr);
    j["zone_visuelle"] = r.visual ? toJson(*r.visual) : nlohmann::json(nullptr);
    const auto& t = r.timings;
    j["temps_ms"] = {{"detection", round2(t.detectMs)}, {"redressement", round2(t.warpMs)},
                     {"localisation_mrz", round2(t.locateMs)}, {"qualite", round2(t.qualityMs)},
                     {"ocr", round2(t.ocrMs)}, {"analyse", round2(t.parseMs)}, {"zone_visuelle", round2(t.visualMs)}, {"total", round2(t.totalMs)}};
    return j;
}

}  // namespace cardsense
