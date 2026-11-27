#include "cardsense/visual_zone.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <fstream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <tesseract/baseapi.h>

namespace cardsense {
namespace {

std::string clean(std::string text) {
    std::replace(text.begin(), text.end(), '\n', ' ');
    while (!text.empty() && text.back() == ' ') text.pop_back();
    while (!text.empty() && text.front() == ' ') text.erase(text.begin());
    return text;
}

// Texte imprimé -> forme comparable à la MRZ : « Leïla-Zoé » -> « LEILA ZOE ».
// Un « l » minuscule en début de mot est un « I » majuscule mal lu (« llyas » -> « Ilyas ») :
// les noms imprimés commencent par une majuscule.
std::string comparable(std::string_view text) {
    std::string fixed(text);
    for (std::size_t i = 0; i < fixed.size(); ++i)
        if (fixed[i] == 'l' && (i == 0 || fixed[i - 1] == ' ' || fixed[i - 1] == '-')) fixed[i] = 'I';
    std::string t = mrz::transliterate(fixed);
    std::replace(t.begin(), t.end(), '<', ' ');
    // Mots d'une seule lettre au début ou à la fin : bord de cadre ou trait lu comme « l » ou « I ».
    std::vector<std::string> words;
    std::string word;
    for (char c : t + " ") {
        if (c != ' ') {
            word.push_back(c);
        } else if (!word.empty()) {
            words.push_back(word);
            word.clear();
        }
    }
    while (!words.empty() && words.front().size() == 1) words.erase(words.begin());
    while (!words.empty() && words.back().size() == 1) words.pop_back();
    std::string out;
    for (const auto& w : words) out += (out.empty() ? "" : " ") + w;
    return out;
}

// Une correction du nom n'est retenue que pour des substitutions (même longueur) qui ne
// portent pas sur I/L : dans un texte en minuscules, Tesseract confond « l » et « i ».
bool correctable(const std::string& mrzValue, const std::string& printed) {
    if (mrzValue.size() != printed.size()) return false;
    for (std::size_t i = 0; i < printed.size(); ++i) {
        if (mrzValue[i] == printed[i]) continue;
        if (mrzValue[i] == ' ' || printed[i] == ' ') return false;
        if (std::string("IL1").find(printed[i]) != std::string::npos ||
            std::string("IL1").find(mrzValue[i]) != std::string::npos)
            return false;
    }
    return true;
}

std::string digitsOf(const std::string& text) {
    std::string out;
    for (char c : text)
        if (std::isdigit(static_cast<unsigned char>(c))) out.push_back(c);
    return out;
}

const std::string kNameAlphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -'ÀÂÄÉÈÊËÎÏÔÖÙÛÜÇàâäéèêëîïôöùûüç";

}  // namespace

std::string_view toString(VisualStatus status) {
    switch (status) {
        case VisualStatus::Match: return "identique";
        case VisualStatus::Corrected: return "corrigé";
        case VisualStatus::Mismatch: return "différent";
        case VisualStatus::Unreadable: return "illisible";
    }
    return "?";
}

VisualTemplate VisualTemplate::load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("modèle de carte introuvable : " + path);
    const auto j = nlohmann::json::parse(in);
    VisualTemplate t;
    t.name = j.at("nom").get<std::string>();
    t.documentCode = j.at("code_document").get<std::string>();
    t.issuingState = j.at("etat").get<std::string>();
    t.reference = {j.at("taille_reference")[0].get<int>(), j.at("taille_reference")[1].get<int>()};
    if (j.contains("mrz")) {
        const auto& m = j.at("mrz");
        t.mrz = cv::Rect(m[0].get<int>(), m[1].get<int>(), m[2].get<int>(), m[3].get<int>());
    }
    for (const auto& [key, r] : j.at("champs").items())
        t.fields[key] = cv::Rect(r[0].get<int>(), r[1].get<int>(), r[2].get<int>(), r[3].get<int>());
    return t;
}

bool VisualTemplate::appliesTo(const mrz::Document& d) const {
    return d.issuingState == issuingState && d.documentCode == documentCode;
}

cv::Rect VisualTemplate::fieldIn(const std::string& field, cv::Size card, const std::optional<cv::Rect>& mrzFound) const {
    const cv::Rect r = fields.at(field);
    const cv::Rect bounds(0, 0, card.width, card.height);
    const double cardSx = static_cast<double>(card.width) / reference.width;
    const double cardSy = static_cast<double>(card.height) / reference.height;
    if (mrz && mrzFound && mrz->width > 0 && mrz->height > 0) {
        const double sx = static_cast<double>(mrzFound->width) / mrz->width;
        const double sy = static_cast<double>(mrzFound->height) / mrz->height;
        // Ancrage plausible seulement si l'échelle reste proche de celle de la carte.
        if (std::abs(sx / cardSx - 1.0) < 0.25 && std::abs(sy / cardSy - 1.0) < 0.25) {
            const double x = mrzFound->x + (r.x - mrz->x) * sx;
            const double y = mrzFound->y + (r.y - mrz->y) * sy;
            return cv::Rect(cvRound(x), cvRound(y), cvRound(r.width * sx), cvRound(r.height * sy)) & bounds;
        }
    }
    return cv::Rect(cvRound(r.x * cardSx), cvRound(r.y * cardSy), cvRound(r.width * cardSx), cvRound(r.height * cardSy)) &
           bounds;
}

bool VisualCheck::consistent() const {
    return std::none_of(fields.begin(), fields.end(),
                        [](const VisualField& f) { return f.blocking && f.status == VisualStatus::Mismatch; });
}

struct VisualZoneReader::Impl {
    tesseract::TessBaseAPI api;
};

VisualZoneReader::VisualZoneReader(const std::string& tessdataPath, const std::string& language)
    : impl_(std::make_unique<Impl>()) {
    const char* path = tessdataPath.empty() ? nullptr : tessdataPath.c_str();
    if (impl_->api.Init(path, language.c_str(), tesseract::OEM_LSTM_ONLY) != 0)
        throw std::runtime_error("Tesseract : langue « " + language + " » introuvable (paquet tesseract-ocr-" + language + ")");
    impl_->api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
    impl_->api.SetVariable("debug_file", "/dev/null");
}

VisualZoneReader::~VisualZoneReader() { impl_->api.End(); }

std::string VisualZoneReader::read(const cv::Mat& cardBgr, const cv::Rect& field, const std::string& whitelist,
                                   int* confidence) {
    // Le redressement n'est pas parfait : on cherche la ligne de texte dans une zone plus haute
    // que le champ du modèle, puis on garde la bande la plus « encrée » (valeur en gras), ce qui
    // écarte l'intitulé gris au-dessus et le champ de la ligne suivante.
    const cv::Rect bounds(0, 0, cardBgr.cols, cardBgr.rows);
    const int margin = field.height / 2;
    const cv::Rect search = cv::Rect(field.x, field.y - margin, field.width, field.height + 2 * margin) & bounds;
    // Canal rouge : le filigrane rouge « SPÉCIMEN » y devient presque blanc, le texte noir reste noir.
    std::vector<cv::Mat> channels;
    cv::split(cardBgr(search), channels);
    const cv::Mat& red = channels[2];
    cv::Mat ink;
    cv::threshold(red, ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    // Les traits fins des guilloches disparaissent à l'ouverture, pas les lettres en gras.
    cv::morphologyEx(ink, ink, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {2, 2}));
    cv::Mat rows;
    cv::reduce(ink, rows, 1, cv::REDUCE_SUM, CV_32S);
    // Score d'une bande : quantité d'encre, pénalisée par l'éloignement du centre attendu.
    const double expected = (field.y + field.height / 2.0) - search.y;
    int bestStart = 0, bestEnd = red.rows;
    double bestScore = -1, ink_ = 0;
    for (int y = 0, start = -1; y <= rows.rows; ++y) {
        const int value = y < rows.rows ? rows.at<int>(y, 0) : 0;
        const bool inked = value > 255 * 3;
        if (inked) {
            if (start < 0) start = y, ink_ = 0;
            ink_ += value;
        } else if (start >= 0) {
            const double distance = ((start + y) / 2.0 - expected) / (field.height * 0.5);
            const double score = ink_ / (1.0 + distance * distance);
            if (score > bestScore && y - start >= field.height / 4) bestScore = score, bestStart = start, bestEnd = y;
            start = -1;
        }
    }
    const cv::Rect band = cv::Rect(0, bestStart - 4, red.cols, bestEnd - bestStart + 8) & cv::Rect(0, 0, red.cols, red.rows);
    cv::Mat crop;
    cv::resize(red(band), crop, cv::Size(), 2.0, 2.0, cv::INTER_CUBIC);
    cv::copyMakeBorder(crop, crop, 10, 10, 10, 10, cv::BORDER_REPLICATE);
    auto& api = impl_->api;
    api.SetVariable("tessedit_char_whitelist", whitelist.c_str());
    api.SetImage(crop.data, crop.cols, crop.rows, 1, static_cast<int>(crop.step));
    api.SetSourceResolution(300);
    std::unique_ptr<char[]> text(api.GetUTF8Text());
    if (confidence) *confidence = api.MeanTextConf();
    return clean(text ? text.get() : "");
}

int editDistance(const std::string& a, const std::string& b) {
    std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) prev[j] = static_cast<int>(j);
    for (std::size_t i = 1; i <= a.size(); ++i) {
        cur[0] = static_cast<int>(i);
        for (std::size_t j = 1; j <= b.size(); ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1] ? 1 : 0)});
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

VisualCheck crossCheck(mrz::Document& doc, const cv::Mat& card, const VisualTemplate& layout,
                       VisualZoneReader& reader, const std::optional<cv::Rect>& mrzFound) {
    VisualCheck check;
    check.templateName = layout.name;
    bool nameChanged = false;

    auto compareName = [&](const std::string& field, std::string& mrzValue) {
        if (!layout.fields.contains(field)) return;
        int confidence = 0;
        const std::string printedRaw = reader.read(card, layout.fieldIn(field, card.size(), mrzFound), kNameAlphabet, &confidence);
        std::string printed = comparable(printedRaw);
        // Bruit après le nom (fin de guilloche, bord du filigrane) : si le texte lu commence par la
        // valeur de la MRZ suivie d'une espace, la suite est ignorée.
        if (printed.size() > mrzValue.size() && printed.compare(0, mrzValue.size(), mrzValue) == 0 &&
            printed[mrzValue.size()] == ' ')
            printed.resize(mrzValue.size());
        VisualField f{field, mrzValue, printedRaw, VisualStatus::Unreadable, true};
        // Lecture peu sûre : on ne conclut pas (ni contradiction, ni correction).
        if (printed.size() < 2 || confidence < 70) {
            check.fields.push_back(f);
            return;
        }
        // La MRZ peut tronquer un nom long : seul le début est comparé dans ce cas.
        const std::string printedCut = printed.substr(0, std::max(mrzValue.size(), std::min(printed.size(), mrzValue.size())));
        const int distance = editDistance(mrzValue, printed.size() > mrzValue.size() && mrzValue.size() >= 20 ? printedCut : printed);
        if (distance == 0) {
            f.status = VisualStatus::Match;
        } else if (distance <= 2 && confidence >= 80 && correctable(mrzValue, printed)) {
            // Deux lectures indépendantes : la zone visuelle (texte net, police proportionnelle, lecture
            // sûre) l'emporte sur un ou deux caractères de la MRZ qui n'ont pas de somme de contrôle.
            f.status = VisualStatus::Corrected;
            doc.corrections.push_back({2, 0, 0, 0, field + " corrigé d'après la zone visuelle : « " + mrzValue + " » -> « " + printed + " »"});
            mrzValue = printed;
            nameChanged = true;
        } else if (distance <= 2 && !correctable(mrzValue, printed) && mrzValue.size() == printed.size()) {
            // Écart limité à I/L : la lecture du texte imprimé n'est pas assez fiable pour trancher.
            f.status = VisualStatus::Unreadable;
        } else {
            f.status = VisualStatus::Mismatch;
        }
        check.fields.push_back(f);
    };
    compareName("nom", doc.surname);
    compareName("prenoms", doc.givenNames);
    if (nameChanged && doc.format == mrz::Format::TD1 && doc.lines.size() == 3) {
        std::string line = mrz::transliterate(doc.surname) + "<<" + mrz::transliterate(doc.givenNames);
        line.resize(30, '<');
        doc.lines[2] = line;
    }

    auto compareExact = [&](const std::string& field, const std::string& mrzValue, const std::string& printed,
                            bool readable) {
        VisualField f{field, mrzValue, printed, VisualStatus::Unreadable, false};
        if (readable) f.status = printed == mrzValue ? VisualStatus::Match : VisualStatus::Mismatch;
        check.fields.push_back(f);
    };
    if (layout.fields.contains("numero_document")) {
        const auto printed = comparable(reader.read(card, layout.fieldIn("numero_document", card.size(), mrzFound),
                                                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"));
        // Dans la police imprimée, 0/O, 1/I, 5/S, 8/B et 2/Z se ressemblent : on les compare par classe
        // (le numéro est déjà protégé par sa somme de contrôle dans la MRZ).
        auto canonical = [](std::string s) {
            for (char& c : s) {
                if (c == '0' || c == 'Q') c = 'O';
                else if (c == '1') c = 'I';
                else if (c == '5') c = 'S';
                else if (c == '8') c = 'B';
                else if (c == '2') c = 'Z';
            }
            return s;
        };
        VisualField f{"numero_document", doc.documentNumber, printed, VisualStatus::Unreadable, false};
        if (printed.size() >= 5)
            f.status = canonical(printed) == canonical(doc.documentNumber) ? VisualStatus::Match : VisualStatus::Mismatch;
        check.fields.push_back(f);
    }
    for (const auto& [field, date] : {std::pair{std::string("date_naissance"), doc.birthDate},
                                      std::pair{std::string("date_expiration"), doc.expiryDate}}) {
        if (!layout.fields.contains(field) || !date) continue;
        const auto raw = reader.read(card, layout.fieldIn(field, card.size(), mrzFound), "0123456789.");
        const auto digits = digitsOf(raw);  // JJMMAAAA
        const std::string printed =
            digits.size() == 8 ? digits.substr(4, 4) + "-" + digits.substr(2, 2) + "-" + digits.substr(0, 2) : raw;
        compareExact(field, date->iso(), printed, digits.size() == 8);
    }
    return check;
}

nlohmann::json toJson(const VisualCheck& check) {
    nlohmann::json fields = nlohmann::json::array();
    for (const auto& f : check.fields)
        fields.push_back({{"champ", f.field}, {"mrz", f.mrz}, {"imprime", f.printed},
                          {"statut", std::string(toString(f.status))}, {"bloquant", f.blocking}});
    return {{"modele", check.templateName}, {"coherent", check.consistent()}, {"champs", fields}};
}

}  // namespace cardsense
