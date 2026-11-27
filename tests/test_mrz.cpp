// Les exemples viennent des spécimens publiés par l'ICAO (Doc 9303) pour l'État fictif « Utopia » (UTO).
#include <gtest/gtest.h>

#include "cardsense/mrz.hpp"

using namespace cardsense::mrz;

namespace {
const std::vector<std::string> kTd1{
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
};
const std::vector<std::string> kTd2{
    "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<",
    "D231458907UTO7408122F1204159<<<<<<<6",
};
const std::vector<std::string> kTd3{
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
};

Document parseOk(std::vector<std::string> lines, ParseOptions options = {}) {
    auto result = parse(std::move(lines), options);
    EXPECT_TRUE(result) << (result.error ? result.error->message : "");
    return result ? *result.document : Document{};
}
}  // namespace

TEST(CheckDigit, ValeursDesCaracteres) {
    EXPECT_EQ(charValue('0'), 0);
    EXPECT_EQ(charValue('9'), 9);
    EXPECT_EQ(charValue('A'), 10);
    EXPECT_EQ(charValue('Z'), 35);
    EXPECT_EQ(charValue('<'), 0);
    EXPECT_EQ(charValue('a'), -1);
}

TEST(CheckDigit, ExemplesIcao) {
    EXPECT_EQ(checkDigit("L898902C3"), '6');
    EXPECT_EQ(checkDigit("740812"), '2');
    EXPECT_EQ(checkDigit("120415"), '9');
    EXPECT_EQ(checkDigit("ZE184226B<<<<<"), '1');
    EXPECT_EQ(checkDigit("D23145890"), '7');
}

TEST(Parse, SpecimenTd1) {
    const auto doc = parseOk(kTd1);
    EXPECT_EQ(doc.format, Format::TD1);
    EXPECT_EQ(doc.documentCode, "I");
    EXPECT_EQ(doc.issuingState, "UTO");
    EXPECT_EQ(doc.documentNumber, "D23145890");
    EXPECT_EQ(doc.surname, "ERIKSSON");
    EXPECT_EQ(doc.givenNames, "ANNA MARIA");
    EXPECT_EQ(doc.sex, 'F');
    EXPECT_EQ(doc.nationality, "UTO");
    EXPECT_EQ(doc.birthDate->iso(), "1974-08-12");
    EXPECT_EQ(doc.expiryDate->iso(), "2012-04-15");
    EXPECT_TRUE(doc.checksValid());
    EXPECT_TRUE(doc.corrections.empty());
    EXPECT_TRUE(doc.expiredOn({2026, 11, 26}));
}

TEST(Parse, SpecimenTd2) {
    const auto doc = parseOk(kTd2);
    EXPECT_EQ(doc.format, Format::TD2);
    EXPECT_EQ(doc.documentNumber, "D23145890");
    EXPECT_EQ(doc.givenNames, "ANNA MARIA");
    EXPECT_TRUE(doc.checksValid());
}

TEST(Parse, SpecimenTd3Passeport) {
    const auto doc = parseOk(kTd3);
    EXPECT_EQ(doc.format, Format::TD3);
    EXPECT_EQ(doc.documentCode, "P");
    EXPECT_EQ(doc.documentNumber, "L898902C3");
    EXPECT_EQ(doc.optionalData1, "ZE184226B");
    EXPECT_EQ(doc.checks.size(), 5u);
    EXPECT_TRUE(doc.checksValid());
}

TEST(Parse, ChiffreDeControleFauxDetecte) {
    auto lines = kTd3;
    lines[1][9] = '7';  // contrôle du numéro de document
    ParseOptions strict;
    strict.repairOcrErrors = false;
    const auto doc = parseOk(lines, strict);
    EXPECT_FALSE(doc.checksValid());
    EXPECT_FALSE(doc.checks[0].ok());
    EXPECT_EQ(doc.checks[0].expected, '6');
}

TEST(Repair, LettresLuesALaPlaceDeChiffresDansLesDates) {
    auto lines = kTd1;
    lines[1] = "74O8I2ZF12O4I59UTO<<<<<<<<<<<6";  // O pour 0, I pour 1, Z pour 2
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.lines[1], kTd1[1]);
    EXPECT_TRUE(doc.checksValid());
    EXPECT_GE(doc.corrections.size(), 5u);
}

TEST(Repair, ChiffresLusALaPlaceDeLettresDansLeNomEtLePays) {
    auto lines = kTd1;
    lines[0] = "I<UT0D231458907<<<<<<<<<<<<<<<";
    lines[2] = "ER1KSS0N<<ANNA<MAR1A<<<<<<<<<<";
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.issuingState, "UTO");
    EXPECT_EQ(doc.surname, "ERIKSSON");
    EXPECT_EQ(doc.givenNames, "ANNA MARIA");
}

TEST(Repair, NumeroDeDocumentCorrigeParLaSommeDeControle) {
    auto lines = kTd3;
    lines[1][5] = 'O';  // L8989O2C3 : le contrôle '6' n'est vérifié qu'avec un zéro
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.documentNumber, "L898902C3");
    EXPECT_TRUE(doc.checksValid());
    ASSERT_FALSE(doc.corrections.empty());
    EXPECT_EQ(doc.corrections.back().from, 'O');
    EXPECT_EQ(doc.corrections.back().to, '0');
}

TEST(Repair, RemplissageLuCommeK) {
    auto lines = kTd1;
    lines[2] = "ERIKSSON<<ANNA<MARIAKKK<KK<<KK";
    lines[0] = "I<UTOD231458907<<<<<<KKKKKKKKK";
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.givenNames, "ANNA MARIA");
    EXPECT_TRUE(doc.checksValid());
}

TEST(Repair, UnNomQuiFinitParKEstConserve) {
    auto lines = kTd1;
    lines[2] = "ERIKSSON<<ERIK<<<<<<<<<<<<<<<<";
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.givenNames, "ERIK");
}

TEST(Repair, LigneTropCourteOuTropLongue) {
    auto lines = kTd1;
    lines[0].pop_back();
    lines[2] += "<<";
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.lines[0].size(), 30u);
    EXPECT_EQ(doc.lines[2].size(), 30u);
    EXPECT_EQ(doc.warnings.size(), 2u);
    EXPECT_TRUE(doc.checksValid());
}

TEST(Normalize, EspacesMinusculesEtChevrons) {
    EXPECT_EQ(normalizeLine(" i<uto d2314 «‹ "), "I<UTOD2314<<");
    EXPECT_EQ(normalizeLine("AB.C,D"), "ABCD");
}

TEST(Parse, NombreDeLignesInvalide) {
    const auto result = parse({"I<UTOD231458907<<<<<<<<<<<<<<<"});
    EXPECT_FALSE(result);
    ASSERT_TRUE(result.error);
}

TEST(Parse, DateImpossibleSignalee) {
    auto lines = kTd1;
    lines[1].replace(0, 7, "740230" + std::string(1, checkDigit("740230")));  // 30 février
    const auto doc = parseOk(lines);
    EXPECT_FALSE(doc.birthDate);
    EXPECT_FALSE(doc.warnings.empty());
}

TEST(Parse, SiecleDeLaDateDeNaissance) {
    Identity id{Format::TD1, "ID", "UTO", "X12345678", "DOE", "JANE", "UTO", {2004, 2, 29}, {2034, 2, 28}, 'F', {}, {}};
    const auto doc = parseOk(compose(id));
    EXPECT_EQ(doc.birthDate->year, 2004);  // 04 <= 26 : années 2000
    EXPECT_EQ(doc.expiryDate->year, 2034);
}

TEST(Compose, RetrouveLesSpecimensIcao) {
    Identity id;
    id.format = Format::TD1;
    id.documentCode = "I";
    id.issuingState = "UTO";
    id.documentNumber = "D23145890";
    id.surname = "Eriksson";
    id.givenNames = "Anna Maria";
    id.nationality = "UTO";
    id.birthDate = {1974, 8, 12};
    id.expiryDate = {2012, 4, 15};
    id.sex = 'F';
    EXPECT_EQ(compose(id), kTd1);

    id.format = Format::TD3;
    id.documentCode = "P";
    id.documentNumber = "L898902C3";
    id.optionalData1 = "ZE184226B";
    EXPECT_EQ(compose(id), kTd3);
}

TEST(Compose, AccentsEtTiretsTranslitteres) {
    Identity id{Format::TD1, "ID", "UTO", "AB1234567", "El Amrani-Benali", "Zoé", "UTO", {1999, 1, 2}, {2031, 3, 4}, 'F', {}, {}};
    const auto lines = compose(id);
    EXPECT_EQ(lines[2], "EL<AMRANI<BENALI<<ZOE<<<<<<<<<");
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.surname, "EL AMRANI BENALI");
    EXPECT_EQ(doc.givenNames, "ZOE");
    EXPECT_TRUE(doc.checksValid());
}

TEST(Parse, NumeroLongTd1DansLaZoneFacultative) {
    // Numéro de 12 caractères : « < » en position 15, suite + contrôle dans la zone facultative.
    const std::string number = "ABC123456789";
    std::string line1 = "I<UTO" + number.substr(0, 9) + "<" + number.substr(9) + checkDigit(number);
    line1.append(30 - line1.size(), '<');
    std::string line2 = "7408122F1204159UTO<<<<<<<<<<<";
    line2 += checkDigit(line1.substr(5, 25) + line2.substr(0, 7) + line2.substr(8, 7) + line2.substr(18, 11));
    ParseOptions strict;
    strict.repairOcrErrors = false;
    const auto doc = parseOk({line1, line2, kTd1[2]}, strict);
    EXPECT_EQ(doc.documentNumber, number);
    EXPECT_TRUE(doc.checksValid());
}

TEST(Repair, ChiffreDeDateMalLuRetrouveGraceAuxDeuxControles) {
    auto lines = kTd1;
    lines[1][13] = '6';  // 120415 lu 120416 : contrôle du champ et contrôle global faux
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.lines[1], kTd1[1]);
    EXPECT_TRUE(doc.checksValid());
}

TEST(Repair, CorrectionDeDateNonConfirmeeAnnulee) {
    auto lines = kTd1;
    lines[1][13] = '6';
    lines[1][29] = '0';  // contrôle global lui aussi abîmé : rien ne confirme la correction
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.lines[1].substr(8, 6), "120416");
    EXPECT_FALSE(doc.checksValid());
}

TEST(Limite, CertainesInversionsNeSontPasDetectables) {
    // Limite connue du chiffre de contrôle ICAO : inverser deux caractères voisins dont la
    // différence de valeur est un multiple de 5 laisse la somme inchangée (ici A=10 et P=25).
    EXPECT_EQ(checkDigit("CEMAEIPAI"), checkDigit("CEMAEIAPI"));
}

TEST(Repair, LettresParasitesApresLaFinDuNom) {
    auto lines = kTd1;
    lines[2] = "ERIKSSON<<ANNA<MARIA<<<SSS5S<";
    lines[2] += "<";
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.lines[2], kTd1[2]);
    EXPECT_EQ(doc.givenNames, "ANNA MARIA");
}

TEST(StateCodes, CodesConnus) {
    EXPECT_TRUE(isKnownStateCode("MAR"));
    EXPECT_TRUE(isKnownStateCode("FRA"));
    EXPECT_TRUE(isKnownStateCode("D"));
    EXPECT_TRUE(isKnownStateCode("UTO"));
    EXPECT_FALSE(isKnownStateCode("UTD"));
    EXPECT_FALSE(isKnownStateCode("XYZ"));
}

TEST(Repair, CodePaysInconnuCorrigeSiUneSeuleSolution) {
    auto lines = kTd1;
    lines[0].replace(2, 3, "UTD");  // le code n'a pas de somme de contrôle
    const auto doc = parseOk(lines);
    EXPECT_EQ(doc.issuingState, "UTO");
    EXPECT_TRUE(doc.valid());
}

TEST(Parse, CodePaysInconnuRendLeDocumentInvalide) {
    auto lines = kTd1;
    lines[1].replace(15, 3, "XYZ");
    lines[1][29] = checkDigit(lines[0].substr(5, 25) + lines[1].substr(0, 7) + lines[1].substr(8, 7) + lines[1].substr(18, 11));
    const auto doc = parseOk(lines);
    EXPECT_TRUE(doc.checksValid());
    EXPECT_FALSE(doc.valid());
}

TEST(Parse, ChiffreDansLeNomRendLeDocumentInvalide) {
    auto lines = kTd1;
    lines[2] = "3RIKSSON<<ANNA<MARIA<<<<<<<<<<";  // « 3 » n'a pas d'équivalent lettre : il reste
    const auto doc = parseOk(lines);
    EXPECT_TRUE(doc.checksValid());  // le nom n'entre dans aucune somme de contrôle
    EXPECT_FALSE(doc.valid());
}
