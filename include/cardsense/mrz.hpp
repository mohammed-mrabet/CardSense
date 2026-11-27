// Lecture et validation des zones de lecture automatique (MRZ) des documents
// de voyage, selon le document ICAO 9303 (formats TD1, TD2 et TD3).
// Ce module ne dépend ni d'OpenCV ni de Tesseract : il prend du texte et
// renvoie des champs typés avec le résultat de chaque somme de contrôle.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cardsense::mrz {

enum class Format { TD1, TD2, TD3 };

std::string_view toString(Format format);

struct Date {
    int year = 0;
    int month = 0;
    int day = 0;
    std::string iso() const;  // AAAA-MM-JJ
    friend bool operator==(const Date&, const Date&) = default;
};

// Une somme de contrôle : nom du champ, chiffre lu, chiffre attendu.
struct Check {
    std::string field;
    char read = '<';
    char expected = '0';
    bool ok() const { return read == expected || (read == '<' && expected == '0'); }
};

// Une correction appliquée au texte reconnu par l'OCR (ex. « O » lu à la place de « 0 »).
struct Correction {
    int line = 0;
    int column = 0;
    char from = 0;
    char to = 0;
    std::string reason;
};

struct Document {
    Format format = Format::TD1;
    std::vector<std::string> lines;  // lignes après normalisation et corrections
    std::string documentCode;
    std::string issuingState;
    std::string documentNumber;
    std::string optionalData1;
    std::string optionalData2;
    std::optional<Date> birthDate;
    std::optional<Date> expiryDate;
    char sex = '<';
    std::string nationality;
    std::string surname;
    std::string givenNames;
    std::vector<Check> checks;
    std::vector<Correction> corrections;
    std::vector<std::string> warnings;

    bool checksValid() const;
    // Sommes de contrôle valides, codes d'État / de nationalité connus et nom sans chiffre. Les champs
    // sans somme de contrôle (codes pays, nom) ne sont protégés que par ces règles de vraisemblance.
    bool valid() const;
    bool expiredOn(const Date& today) const;
};

struct ParseError {
    std::string message;
};

// Résultat d'une lecture : soit un document, soit une erreur explicite.
struct ParseResult {
    std::optional<Document> document;
    std::optional<ParseError> error;
    explicit operator bool() const { return document.has_value(); }
};

// Date du jour (UTC), utilisée par défaut pour le siècle des dates et la validité du document.
Date today();

struct ParseOptions {
    // Année de référence pour choisir le siècle des dates de naissance (AA > année courante => 19AA).
    int referenceYear = today().year;
    // Corriger les confusions typiques de l'OCR à l'aide du type de chaque position
    // et des sommes de contrôle. Désactivé pour une validation stricte.
    bool repairOcrErrors = true;
};

// Valeur d'un caractère MRZ : 0-9, A=10 ... Z=35, '<'=0. -1 si invalide.
int charValue(char c);

// Chiffre de contrôle ICAO (pondérations 7, 3, 1 répétées, modulo 10).
char checkDigit(std::string_view data);

// Nettoie du texte brut issu de l'OCR : majuscules, suppression des espaces,
// caractères proches de '<' (« ‹ », « « », « ( »...) ramenés à '<'.
std::string normalizeLine(std::string_view raw);

// Translittération vers l'alphabet MRZ : majuscules sans accents, espaces et tirets -> '<'.
std::string transliterate(std::string_view text);

// Code d'État ou d'organisation connu (ISO 3166-1 alpha-3 et codes particuliers ICAO, dont UTO).
bool isKnownStateCode(std::string_view code);

// Devine le format à partir du nombre de lignes et de leur longueur.
std::optional<Format> detectFormat(const std::vector<std::string>& lines);

ParseResult parse(std::vector<std::string> lines, const ParseOptions& options = {});

// Construit les lignes MRZ d'un document (utilisé par le générateur de cartes fictives et les tests).
struct Identity {
    Format format = Format::TD1;
    std::string documentCode = "ID";
    std::string issuingState;
    std::string documentNumber;
    std::string surname;
    std::string givenNames;
    std::string nationality;
    Date birthDate;
    Date expiryDate;
    char sex = '<';
    std::string optionalData1;
    std::string optionalData2;
};

std::vector<std::string> compose(const Identity& identity);

}  // namespace cardsense::mrz
