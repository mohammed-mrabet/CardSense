#include "cardsense/mrz.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <tuple>

namespace cardsense::mrz {
namespace {

// Type d'une position dans la MRZ : sert à corriger les confusions de l'OCR.
enum class Kind { Alpha, Numeric, CheckDigit, Alnum, Sex, Name };

struct Span {
    int line;
    int start;
    int length;
    Kind kind;
};

struct Layout {
    Format format;
    int lineCount;
    int lineLength;
};

constexpr std::array<Layout, 3> kLayouts{{
    {Format::TD1, 3, 30},
    {Format::TD2, 2, 36},
    {Format::TD3, 2, 44},
}};

const Layout& layoutOf(Format format) {
    return *std::find_if(kLayouts.begin(), kLayouts.end(), [&](const Layout& l) { return l.format == format; });
}

// Champs de chaque format (ICAO 9303, parties 4 à 6).
std::vector<Span> spansOf(Format format) {
    switch (format) {
        case Format::TD1:
            return {
                {0, 0, 2, Kind::Alpha},      {0, 2, 3, Kind::Alpha},     {0, 5, 9, Kind::Alnum},
                {0, 14, 1, Kind::Alnum},     {0, 15, 15, Kind::Alnum},   {1, 0, 6, Kind::Numeric},
                {1, 6, 1, Kind::CheckDigit}, {1, 7, 1, Kind::Sex},       {1, 8, 6, Kind::Numeric},
                {1, 14, 1, Kind::CheckDigit}, {1, 15, 3, Kind::Alpha},   {1, 18, 11, Kind::Alnum},
                {1, 29, 1, Kind::CheckDigit}, {2, 0, 30, Kind::Name},
            };
        case Format::TD2:
            return {
                {0, 0, 2, Kind::Alpha},       {0, 2, 3, Kind::Alpha},      {0, 5, 31, Kind::Name},
                {1, 0, 9, Kind::Alnum},       {1, 9, 1, Kind::CheckDigit}, {1, 10, 3, Kind::Alpha},
                {1, 13, 6, Kind::Numeric},    {1, 19, 1, Kind::CheckDigit}, {1, 20, 1, Kind::Sex},
                {1, 21, 6, Kind::Numeric},    {1, 27, 1, Kind::CheckDigit}, {1, 28, 7, Kind::Alnum},
                {1, 35, 1, Kind::CheckDigit},
            };
        case Format::TD3:
            return {
                {0, 0, 2, Kind::Alpha},       {0, 2, 3, Kind::Alpha},      {0, 5, 39, Kind::Name},
                {1, 0, 9, Kind::Alnum},       {1, 9, 1, Kind::CheckDigit}, {1, 10, 3, Kind::Alpha},
                {1, 13, 6, Kind::Numeric},    {1, 19, 1, Kind::CheckDigit}, {1, 20, 1, Kind::Sex},
                {1, 21, 6, Kind::Numeric},    {1, 27, 1, Kind::CheckDigit}, {1, 28, 14, Kind::Alnum},
                {1, 42, 1, Kind::CheckDigit}, {1, 43, 1, Kind::CheckDigit},
            };
    }
    return {};
}

// Confusions les plus fréquentes entre lettres et chiffres.
const std::map<char, char> kToDigit{{'O', '0'}, {'Q', '0'}, {'D', '0'}, {'U', '0'}, {'I', '1'}, {'L', '1'},
                                    {'T', '1'}, {'Z', '2'}, {'S', '5'}, {'G', '6'}, {'B', '8'}, {'A', '4'}};
const std::map<char, char> kToLetter{{'0', 'O'}, {'1', 'I'}, {'2', 'Z'}, {'4', 'A'},
                                     {'5', 'S'}, {'6', 'G'}, {'8', 'B'}};
// Chiffres que l'OCR confond entre eux (formes proches en police à chasse fixe).
const std::vector<std::pair<char, char>> kSimilarDigits{{'0', '6'}, {'0', '8'}, {'3', '8'}, {'5', '6'}, {'6', '8'},
                                                        {'1', '7'}, {'5', '9'}, {'8', '9'}, {'0', '9'}, {'2', '7'}};
// Paires ambiguës testées quand une somme de contrôle échoue sur un champ alphanumérique.
const std::vector<std::pair<char, char>> kAmbiguous{{'0', 'O'}, {'1', 'I'}, {'2', 'Z'}, {'5', 'S'},
                                                    {'6', 'G'}, {'8', 'B'}, {'0', 'D'}, {'0', 'Q'}};

bool isFillerish(char c) { return c == '<' || c == 'K'; }

std::string trimSpaces(std::string s) {
    std::string out;
    for (char c : s) {
        if (c == ' ' && (out.empty() || out.back() == ' ')) continue;
        out.push_back(c);
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string fieldText(std::string_view raw) {
    std::string s(raw);
    std::replace(s.begin(), s.end(), '<', ' ');
    return trimSpaces(s);
}

std::optional<Date> parseDate(std::string_view yymmdd, bool isBirth, int referenceYear) {
    if (yymmdd.size() != 6) return std::nullopt;
    for (char c : yymmdd)
        if (!std::isdigit(static_cast<unsigned char>(c))) return std::nullopt;
    const int yy = (yymmdd[0] - '0') * 10 + (yymmdd[1] - '0');
    const int mm = (yymmdd[2] - '0') * 10 + (yymmdd[3] - '0');
    const int dd = (yymmdd[4] - '0') * 10 + (yymmdd[5] - '0');
    if (mm < 1 || mm > 12 || dd < 1) return std::nullopt;
    const int refYY = referenceYear % 100;
    const int century = referenceYear - refYY;
    // Naissance : jamais dans le futur. Expiration : au plus ~50 ans après l'année de référence.
    const int year = isBirth ? (yy > refYY ? century - 100 + yy : century + yy)
                             : (yy + century < referenceYear - 50 ? century + 100 + yy : century + yy);
    static constexpr std::array<int, 12> days{31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    const int maxDay = days[mm - 1] + (mm == 2 && leap ? 1 : 0);
    if (dd > maxDay) return std::nullopt;
    return Date{year, mm, dd};
}

class Parser {
public:
    Parser(Format format, std::vector<std::string> lines, const ParseOptions& options)
        : format_(format), lines_(std::move(lines)), options_(options) {}

    Document run() {
        Document doc;
        doc.format = format_;
        fixLengths(doc);
        if (options_.repairOcrErrors) {
            repairByPositionType(doc);
            repairFillers(doc);
        }
        if (options_.repairOcrErrors) repairStateCodes(doc);
        extract(doc);
        if (options_.repairOcrErrors) repairWithCheckDigits(doc);
        doc.lines = lines_;
        return doc;
    }

private:
    Format format_;
    std::vector<std::string> lines_;
    ParseOptions options_;

    void record(Document& doc, int line, int column, char to, std::string reason) {
        char& c = lines_[line][column];
        if (c == to) return;
        doc.corrections.push_back({line, column, c, to, std::move(reason)});
        c = to;
    }

    void fixLengths(Document& doc) {
        const auto& layout = layoutOf(format_);
        for (std::size_t i = 0; i < lines_.size(); ++i) {
            auto& line = lines_[i];
            const auto expected = static_cast<std::size_t>(layout.lineLength);
            if (line.size() == expected) continue;
            doc.warnings.push_back("ligne " + std::to_string(i + 1) + " : " + std::to_string(line.size()) +
                                   " caractères au lieu de " + std::to_string(expected));
            if (line.size() > expected) {
                // Des caractères parasites apparaissent surtout en fin de ligne (bord de la carte).
                line.resize(expected);
            } else {
                line.append(expected - line.size(), '<');
            }
        }
    }

    void repairByPositionType(Document& doc) {
        for (const auto& span : spansOf(format_)) {
            for (int k = 0; k < span.length; ++k) {
                const int col = span.start + k;
                const char c = lines_[span.line][col];
                switch (span.kind) {
                    case Kind::Numeric:
                    case Kind::CheckDigit:
                        if (auto it = kToDigit.find(c); it != kToDigit.end())
                            record(doc, span.line, col, it->second, "chiffre attendu");
                        else if (span.kind == Kind::Numeric && c == '<')
                            doc.warnings.push_back("date incomplète");
                        break;
                    case Kind::Alpha:
                    case Kind::Name:
                        if (auto it = kToLetter.find(c); it != kToLetter.end())
                            record(doc, span.line, col, it->second, "lettre attendue");
                        break;
                    case Kind::Sex:
                        if (c == 'H') record(doc, span.line, col, 'M', "sexe : M, F ou <");
                        else if (c != 'M' && c != 'F' && c != '<' && c != 'X')
                            record(doc, span.line, col, '<', "sexe : M, F ou <");
                        break;
                    case Kind::Alnum:
                        break;
                }
            }
        }
    }

    // Codes pays (sans somme de contrôle) : un code inconnu est corrigé s'il existe une seule
    // substitution O/D/Q/U ou C/G qui donne un code connu (« UTD » -> « UTO »).
    void repairStateCodes(Document& doc) {
        static const std::vector<std::vector<char>> groups{{'O', 'D', 'Q', 'U'}, {'C', 'G'}, {'B', 'E'}, {'I', 'L', 'T'}};
        std::vector<std::pair<int, int>> fields;  // (ligne, début)
        fields.emplace_back(0, 2);
        fields.emplace_back(1, format_ == Format::TD1 ? 15 : 10);
        for (const auto& [line, start] : fields) {
            const std::string code = lines_[line].substr(start, 3);
            std::string trimmed = code;
            while (!trimmed.empty() && trimmed.back() == '<') trimmed.pop_back();
            if (trimmed.empty() || isKnownStateCode(trimmed)) continue;
            std::vector<std::string> found;
            for (int i = 0; i < 3; ++i)
                for (const auto& group : groups)
                    if (std::find(group.begin(), group.end(), code[i]) != group.end())
                        for (char alt : group) {
                            if (alt == code[i]) continue;
                            std::string candidate = code;
                            candidate[i] = alt;
                            std::string t = candidate;
                            while (!t.empty() && t.back() == '<') t.pop_back();
                            if (isKnownStateCode(t)) found.push_back(candidate);
                        }
            if (found.size() == 1) {
                for (int i = 0; i < 3; ++i)
                    if (found[0][i] != code[i]) record(doc, line, start + i, found[0][i], "code pays inconnu");
            } else {
                doc.warnings.push_back("code pays inconnu : " + trimmed);
            }
        }
    }

    // Tesseract lit souvent les caractères de remplissage « <<< » comme « KKK ».
    // On ne corrige que les suites finales d'au moins 3 caractères K/< d'un champ,
    // pour ne pas abîmer un nom qui se termine par K (ERIK<<ANNA).
    void repairFillers(Document& doc) {
        for (const auto& span : spansOf(format_)) {
            if (span.kind != Kind::Name && span.kind != Kind::Alnum) continue;
            auto& line = lines_[span.line];
            int end = span.start + span.length;
            int begin = end;
            while (begin > span.start && isFillerish(line[begin - 1])) --begin;
            // « ERIK<<<< » : un K collé à une lettre et suivi d'un vrai « < » termine le nom, on le garde.
            if (begin > span.start && begin + 1 < end && line[begin] == 'K' && line[begin + 1] == '<' &&
                std::isalpha(static_cast<unsigned char>(line[begin - 1])))
                ++begin;
            const int run = end - begin;
            const bool hasK = std::any_of(line.begin() + begin, line.begin() + end, [](char c) { return c == 'K'; });
            if (run >= 3 && hasK) {
                for (int col = begin; col < end; ++col) record(doc, span.line, col, '<', "remplissage lu comme K");
            }
            // Dans un nom, les séparateurs sont « < » (entre deux mots) ou « << » (entre nom et prénoms) :
            // après trois « < » consécutifs, il ne peut plus y avoir que du remplissage.
            // Le champ nom n'a pas de somme de contrôle, cette règle est la seule protection.
            if (span.kind == Kind::Name) {
                const auto fieldStart = line.begin() + span.start;
                const auto fieldEnd = fieldStart + span.length;
                const auto filler = std::search_n(fieldStart, fieldEnd, 3, '<');
                if (filler != fieldEnd)
                    for (auto it = filler; it != fieldEnd; ++it)
                        if (*it != '<')
                            record(doc, span.line, static_cast<int>(it - line.begin()), '<', "remplissage après la fin du nom");
            }
            // Dans un nom, « <K< » isolé entre deux séparateurs est aussi un remplissage.
            if (span.kind == Kind::Name) {
                for (int col = span.start + 1; col < end - 1; ++col)
                    if (line[col] == 'K' && line[col - 1] == '<' && line[col + 1] == '<' && col + 2 < end &&
                        line[col + 2] == '<')
                        record(doc, span.line, col, '<', "remplissage lu comme K");
            }
        }
    }

    // Essaie de rendre valide une somme de contrôle en changeant 1 ou 2 caractères ambigus.
    // N'applique la correction que si elle est unique.
    bool repairField(Document& doc, int line, int start, int length, int checkLine, int checkCol,
                     const std::string& name, const std::vector<std::pair<char, char>>& pairs = kAmbiguous,
                     int maxChanges = 2, const std::function<bool(const std::string&)>& confirm = {}) {
        const std::string original = lines_[line].substr(start, length);
        const char check = lines_[checkLine][checkCol];
        if (checkDigit(original) == check || (check == '<' && checkDigit(original) == '0')) return true;

        auto alternatives = [&](char c) {
            std::vector<char> out;
            for (auto [a, b] : pairs) {
                if (c == a) out.push_back(b);
                if (c == b) out.push_back(a);
            }
            return out;
        };
        std::set<std::string> solutions;
        for (int i = 0; i < length; ++i) {
            for (char a : alternatives(original[i])) {
                std::string candidate = original;
                candidate[i] = a;
                if (checkDigit(candidate) == check) solutions.insert(candidate);
                for (int j = i + 1; maxChanges > 1 && j < length; ++j) {
                    for (char b : alternatives(original[j])) {
                        std::string c2 = candidate;
                        c2[j] = b;
                        if (checkDigit(c2) == check) solutions.insert(c2);
                    }
                }
            }
        }
        // Validation supplémentaire (ex. : le contrôle global doit lui aussi devenir valide).
        if (confirm) std::erase_if(solutions, [&](const std::string& candidate) { return !confirm(candidate); });
        // Une seule substitution est préférée à deux.
        std::vector<std::string> best;
        int bestDistance = 3;
        for (const auto& s : solutions) {
            int distance = 0;
            for (int i = 0; i < length; ++i) distance += s[i] != original[i];
            if (distance < bestDistance) {
                bestDistance = distance;
                best = {s};
            } else if (distance == bestDistance) {
                best.push_back(s);
            }
        }
        if (best.size() != 1) return false;
        for (int i = 0; i < length; ++i)
            if (best[0][i] != original[i])
                record(doc, line, start + i, best[0][i], "somme de contrôle du champ « " + name + " »");
        return true;
    }

    void repairWithCheckDigits(Document& doc) {
        const auto before = doc.corrections.size();
        // Une correction n'est retenue que si le contrôle global devient lui aussi valide.
        auto confirmedBy = [&](int line, int start) {
            return [this, line, start](const std::string& candidate) {
                auto& target = lines_[static_cast<std::size_t>(line)];
                const auto saved = target;
                target.replace(static_cast<std::size_t>(start), candidate.size(), candidate);
                const bool ok = compositeValid();
                target = saved;
                return ok;
            };
        };
        switch (format_) {
            case Format::TD1:
                if (lines_[0][14] != '<') repairField(doc, 0, 5, 9, 0, 14, "numéro de document", kAmbiguous, 2, confirmedBy(0, 5));
                break;
            case Format::TD2:
            case Format::TD3:
                repairField(doc, 1, 0, 9, 1, 9, "numéro de document", kAmbiguous, 2, confirmedBy(1, 0));
                if (format_ == Format::TD3)
                    repairField(doc, 1, 28, 14, 1, 42, "numéro personnel", kAmbiguous, 2, confirmedBy(1, 28));
                break;
        }
        // Dates : un chiffre mal lu (6 pour 0, 8 pour 3...) peut être retrouvé grâce à la somme de
        // contrôle du champ, mais seulement si le contrôle global devient lui aussi valide.
        const auto dateFields = format_ == Format::TD1
                                    ? std::vector<std::array<int, 4>>{{1, 0, 1, 6}, {1, 8, 1, 14}}
                                    : std::vector<std::array<int, 4>>{{1, 13, 1, 19}, {1, 21, 1, 27}};
        for (const auto& [line, start, checkLine, checkCol] : dateFields) {
            const int l = line, from = start;
            const bool birth = from == (format_ == Format::TD1 ? 0 : 13);
            repairField(doc, line, start, 6, checkLine, checkCol, "date", kSimilarDigits, 1,
                        [&](const std::string& candidate) {
                            const auto saved = lines_[static_cast<std::size_t>(l)];
                            lines_[static_cast<std::size_t>(l)].replace(static_cast<std::size_t>(from), 6, candidate);
                            const bool ok = compositeValid() && parseDate(candidate, birth, options_.referenceYear);
                            lines_[static_cast<std::size_t>(l)] = saved;
                            return ok;
                        });
        }
        if (doc.corrections.size() != before) {
            // Les champs ont changé : on les relit pour que tout soit cohérent.
            const auto corrections = doc.corrections;
            const auto warnings = doc.warnings;
            doc = Document{};
            doc.format = format_;
            doc.corrections = corrections;
            doc.warnings = warnings;
            extract(doc);
        }
    }

    bool compositeValid() const {
        const auto& l = lines_;
        switch (format_) {
            case Format::TD1:
                return checkDigit(l[0].substr(5, 25) + l[1].substr(0, 7) + l[1].substr(8, 7) + l[1].substr(18, 11)) == l[1][29];
            case Format::TD2:
                return checkDigit(l[1].substr(0, 10) + l[1].substr(13, 7) + l[1].substr(21, 14)) == l[1][35];
            case Format::TD3:
                return checkDigit(l[1].substr(0, 10) + l[1].substr(13, 7) + l[1].substr(21, 22)) == l[1][43];
        }
        return false;
    }

    void addCheck(Document& doc, std::string field, const std::string& data, char read) {
        doc.checks.push_back({std::move(field), read, checkDigit(data)});
    }

    void extractName(Document& doc, std::string_view raw) {
        const auto sep = raw.find("<<");
        if (sep == std::string_view::npos) {
            doc.surname = fieldText(raw);
            return;
        }
        doc.surname = fieldText(raw.substr(0, sep));
        doc.givenNames = fieldText(raw.substr(sep + 2));
    }

    void extractDates(Document& doc, std::string_view birth, std::string_view expiry) {
        doc.birthDate = parseDate(birth, true, options_.referenceYear);
        doc.expiryDate = parseDate(expiry, false, options_.referenceYear);
        if (!doc.birthDate) doc.warnings.push_back("date de naissance invalide : " + std::string(birth));
        if (!doc.expiryDate) doc.warnings.push_back("date d'expiration invalide : " + std::string(expiry));
    }

    void extract(Document& doc) {
        const auto& l = lines_;
        doc.documentCode = fieldText(l[0].substr(0, 2));
        doc.issuingState = fieldText(l[0].substr(2, 3));
        switch (format_) {
            case Format::TD1: {
                std::string number = l[0].substr(5, 9);
                std::string numberCheckData = number;
                char numberCheck = l[0][14];
                std::string optional1 = l[0].substr(15, 15);
                if (numberCheck == '<' && optional1[0] != '<') {
                    // Numéro de plus de 9 caractères : la suite est dans la zone facultative,
                    // le dernier caractère avant « < » est le chiffre de contrôle.
                    const auto end = optional1.find('<');
                    const std::string rest = optional1.substr(0, end);
                    if (!rest.empty()) {
                        number += rest.substr(0, rest.size() - 1);
                        numberCheckData = number;
                        numberCheck = rest.back();
                        optional1 = end == std::string::npos ? "" : optional1.substr(end);
                    }
                }
                doc.documentNumber = fieldText(number);
                doc.optionalData1 = fieldText(optional1);
                addCheck(doc, "numéro de document", numberCheckData, numberCheck);
                addCheck(doc, "date de naissance", l[1].substr(0, 6), l[1][6]);
                doc.sex = l[1][7];
                addCheck(doc, "date d'expiration", l[1].substr(8, 6), l[1][14]);
                doc.nationality = fieldText(l[1].substr(15, 3));
                doc.optionalData2 = fieldText(l[1].substr(18, 11));
                addCheck(doc, "contrôle global", l[0].substr(5, 25) + l[1].substr(0, 7) + l[1].substr(8, 7) +
                                                    l[1].substr(18, 11), l[1][29]);
                extractDates(doc, std::string_view(l[1]).substr(0, 6), std::string_view(l[1]).substr(8, 6));
                extractName(doc, l[2]);
                break;
            }
            case Format::TD2:
            case Format::TD3: {
                const bool td3 = format_ == Format::TD3;
                extractName(doc, std::string_view(l[0]).substr(5));
                doc.documentNumber = fieldText(l[1].substr(0, 9));
                addCheck(doc, "numéro de document", l[1].substr(0, 9), l[1][9]);
                doc.nationality = fieldText(l[1].substr(10, 3));
                addCheck(doc, "date de naissance", l[1].substr(13, 6), l[1][19]);
                doc.sex = l[1][20];
                addCheck(doc, "date d'expiration", l[1].substr(21, 6), l[1][27]);
                if (td3) {
                    doc.optionalData1 = fieldText(l[1].substr(28, 14));
                    addCheck(doc, "numéro personnel", l[1].substr(28, 14), l[1][42]);
                    addCheck(doc, "contrôle global", l[1].substr(0, 10) + l[1].substr(13, 7) + l[1].substr(21, 22),
                             l[1][43]);
                } else {
                    doc.optionalData1 = fieldText(l[1].substr(28, 7));
                    addCheck(doc, "contrôle global", l[1].substr(0, 10) + l[1].substr(13, 7) + l[1].substr(21, 14),
                             l[1][35]);
                }
                extractDates(doc, std::string_view(l[1]).substr(13, 6), std::string_view(l[1]).substr(21, 6));
                break;
            }
        }
        if (doc.sex != 'M' && doc.sex != 'F' && doc.sex != '<' && doc.sex != 'X')
            doc.warnings.push_back(std::string("sexe inconnu : ") + doc.sex);
    }
};

// Translittération minimale des lettres accentuées (UTF-8) pour la MRZ.
std::string toMrzText(std::string_view text) {
    static const std::map<std::string, char> accents{
        {"À", 'A'}, {"Â", 'A'}, {"Ä", 'A'}, {"Á", 'A'}, {"Ç", 'C'}, {"É", 'E'}, {"È", 'E'}, {"Ê", 'E'},
        {"Ë", 'E'}, {"Î", 'I'}, {"Ï", 'I'}, {"Í", 'I'}, {"Ô", 'O'}, {"Ö", 'O'}, {"Ó", 'O'}, {"Ù", 'U'},
        {"Û", 'U'}, {"Ü", 'U'}, {"Ú", 'U'}, {"Ñ", 'N'}, {"à", 'A'}, {"â", 'A'}, {"ä", 'A'}, {"á", 'A'},
        {"ç", 'C'}, {"é", 'E'}, {"è", 'E'}, {"ê", 'E'}, {"ë", 'E'}, {"î", 'I'}, {"ï", 'I'}, {"í", 'I'},
        {"ô", 'O'}, {"ö", 'O'}, {"ó", 'O'}, {"ù", 'U'}, {"û", 'U'}, {"ü", 'U'}, {"ú", 'U'}, {"ñ", 'N'}};
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c >= 0x80 && i + 1 < text.size()) {
            const auto it = accents.find(std::string(text.substr(i, 2)));
            out.push_back(it != accents.end() ? it->second : '<');
            ++i;
        } else if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::toupper(c)));
        } else {
            out.push_back('<');  // espace, tiret, apostrophe
        }
    }
    return out;
}

std::string fit(std::string s, std::size_t length) {
    if (s.size() > length) s.resize(length);
    s.append(length - s.size(), '<');
    return s;
}

std::string yymmdd(const Date& d) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%02d%02d%02d", d.year % 100, d.month, d.day);
    return buf;
}

}  // namespace

std::string transliterate(std::string_view text) { return toMrzText(text); }

std::string_view toString(Format format) {
    switch (format) {
        case Format::TD1: return "TD1";
        case Format::TD2: return "TD2";
        case Format::TD3: return "TD3";
    }
    return "?";
}

Date today() {
    const auto days = std::chrono::floor<std::chrono::days>(std::chrono::system_clock::now());
    const std::chrono::year_month_day ymd{days};
    return {static_cast<int>(ymd.year()), static_cast<int>(static_cast<unsigned>(ymd.month())),
            static_cast<int>(static_cast<unsigned>(ymd.day()))};
}

std::string Date::iso() const {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02d", year, month, day);
    return buf;
}

bool Document::checksValid() const {
    return !checks.empty() && std::all_of(checks.begin(), checks.end(), [](const Check& c) { return c.ok(); });
}

bool Document::valid() const {
    // Un nom ne contient que des lettres (les espaces viennent des « < ») : un chiffre restant est
    // une erreur d'OCR que les sommes de contrôle ne voient pas.
    auto lettersOnly = [](const std::string& s) {
        return std::all_of(s.begin(), s.end(), [](char c) { return (c >= 'A' && c <= 'Z') || c == ' '; });
    };
    return checksValid() && isKnownStateCode(issuingState) && isKnownStateCode(nationality) &&
           lettersOnly(surname) && lettersOnly(givenNames);
}

bool Document::expiredOn(const Date& today) const {
    if (!expiryDate) return false;
    const auto& e = *expiryDate;
    return std::tie(e.year, e.month, e.day) < std::tie(today.year, today.month, today.day);
}

int charValue(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    if (c == '<') return 0;
    return -1;
}

char checkDigit(std::string_view data) {
    static constexpr std::array<int, 3> weights{7, 3, 1};
    int sum = 0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        const int v = charValue(data[i]);
        sum += (v < 0 ? 0 : v) * weights[i % 3];
    }
    return static_cast<char>('0' + sum % 10);
}

std::string normalizeLine(std::string_view raw) {
    std::string out;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const auto c = static_cast<unsigned char>(raw[i]);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c >= 0x80) {
            // « ‹ » « « » et autres variantes de chevrons en UTF-8 : on les ramène à '<'.
            while (i + 1 < raw.size() && (static_cast<unsigned char>(raw[i + 1]) & 0xC0) == 0x80) ++i;
            out.push_back('<');
            continue;
        }
        if (std::isalnum(c)) out.push_back(static_cast<char>(std::toupper(c)));
        else if (c == '<' || c == '(' || c == '[' || c == '{') out.push_back('<');
        // ponctuation parasite ignorée
    }
    return out;
}

std::optional<Format> detectFormat(const std::vector<std::string>& lines) {
    if (lines.size() == 3) return Format::TD1;
    if (lines.size() != 2) return std::nullopt;
    const auto average = static_cast<double>(lines[0].size() + lines[1].size()) / 2.0;
    // TD2 : 36 caractères, TD3 : 44. On tranche au milieu (40).
    return average < 40 ? Format::TD2 : Format::TD3;
}

ParseResult parse(std::vector<std::string> lines, const ParseOptions& options) {
    lines.erase(std::remove_if(lines.begin(), lines.end(), [](const std::string& l) { return l.empty(); }),
                lines.end());
    for (auto& line : lines) line = normalizeLine(line);
    lines.erase(std::remove_if(lines.begin(), lines.end(), [](const std::string& l) { return l.size() < 10; }),
                lines.end());
    const auto format = detectFormat(lines);
    if (!format) {
        return {std::nullopt, ParseError{"MRZ introuvable : " + std::to_string(lines.size()) +
                                         " ligne(s) exploitable(s), 2 ou 3 attendues"}};
    }
    Parser parser(*format, std::move(lines), options);
    return {parser.run(), std::nullopt};
}

std::vector<std::string> compose(const Identity& id) {
    const std::string name = toMrzText(id.surname) + "<<" + toMrzText(id.givenNames);
    const std::string code = fit(toMrzText(id.documentCode), 2);
    const std::string state = fit(toMrzText(id.issuingState), 3);
    const std::string nationality = fit(toMrzText(id.nationality), 3);
    const std::string number = fit(toMrzText(id.documentNumber), 9);
    const std::string birth = yymmdd(id.birthDate);
    const std::string expiry = yymmdd(id.expiryDate);
    const std::string sex(1, id.sex);
    switch (id.format) {
        case Format::TD1: {
            const std::string line1 =
                code + state + number + checkDigit(number) + fit(toMrzText(id.optionalData1), 15);
            std::string line2 = birth + checkDigit(birth) + sex + expiry + checkDigit(expiry) + nationality +
                                fit(toMrzText(id.optionalData2), 11);
            line2 += checkDigit(line1.substr(5, 25) + line2.substr(0, 7) + line2.substr(8, 7) + line2.substr(18, 11));
            return {line1, line2, fit(name, 30)};
        }
        case Format::TD2: {
            std::string line2 = number + checkDigit(number) + nationality + birth + checkDigit(birth) + sex + expiry +
                                checkDigit(expiry) + fit(toMrzText(id.optionalData1), 7);
            line2 += checkDigit(line2.substr(0, 10) + line2.substr(13, 7) + line2.substr(21, 14));
            return {code + state + fit(name, 31), line2};
        }
        case Format::TD3: {
            const std::string personal = fit(toMrzText(id.optionalData1), 14);
            const char personalCheck = personal == std::string(14, '<') ? '<' : checkDigit(personal);
            std::string line2 = number + checkDigit(number) + nationality + birth + checkDigit(birth) + sex + expiry +
                                checkDigit(expiry) + personal + personalCheck;
            line2 += checkDigit(line2.substr(0, 10) + line2.substr(13, 7) + line2.substr(21, 22));
            return {code + state + fit(name, 39), line2};
        }
    }
    return {};
}

}  // namespace cardsense::mrz
