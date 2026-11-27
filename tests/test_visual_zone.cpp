// Contrôle croisé MRZ / zone visuelle sur des cartes fictives rendues sans déformation.
#include <gtest/gtest.h>

#include "cardsense/synth.hpp"
#include "cardsense/visual_zone.hpp"

using namespace cardsense;

namespace {
struct Fixture {
    CardSynthesizer synth{CARDSENSE_FONT, 21};
    VisualTemplate layout = VisualTemplate::load(CARDSENSE_FONT "/templates/uto_carte_identite.json");
    VisualZoneReader reader;
};

mrz::Document documentFor(const mrz::Identity& id) { return *mrz::parse(mrz::compose(id)).document; }

const VisualField& field(const VisualCheck& check, const std::string& name) {
    return *std::find_if(check.fields.begin(), check.fields.end(), [&](const auto& f) { return f.field == name; });
}
}  // namespace

TEST(VisualZone, DistanceDEdition) {
    EXPECT_EQ(editDistance("BENALI", "BENALI"), 0);
    EXPECT_EQ(editDistance("BENALI", "BENAL"), 1);
    EXPECT_EQ(editDistance("QAMI", "RAMI"), 1);
    EXPECT_EQ(editDistance("", "ABC"), 3);
}

TEST(VisualZone, CarteCoherente) {
    Fixture f;
    auto id = f.synth.randomIdentity();
    id.surname = "Benali";
    id.givenNames = "Salma";
    const cv::Mat card = f.synth.renderCard(id, mrz::compose(id));
    auto doc = documentFor(id);
    ASSERT_TRUE(f.layout.appliesTo(doc));
    const auto check = crossCheck(doc, card, f.layout, f.reader);
    EXPECT_TRUE(check.consistent());
    EXPECT_EQ(field(check, "nom").status, VisualStatus::Match);
    EXPECT_EQ(field(check, "date_naissance").status, VisualStatus::Match);
}

TEST(VisualZone, NomMalLuDansLaMrzCorrigeDApresLeRecto) {
    Fixture f;
    auto id = f.synth.randomIdentity();
    id.surname = "Berrada";
    id.givenNames = "Omar";
    const cv::Mat card = f.synth.renderCard(id, mrz::compose(id));
    auto doc = documentFor(id);
    doc.surname = "BEQRADA";  // erreur d'OCR typique dans la MRZ, invisible pour les sommes de contrôle
    const auto check = crossCheck(doc, card, f.layout, f.reader);
    EXPECT_EQ(field(check, "nom").status, VisualStatus::Corrected);
    EXPECT_EQ(doc.surname, "BERRADA");
    EXPECT_EQ(doc.lines[2].substr(0, 9), "BERRADA<<");
    EXPECT_TRUE(check.consistent());
}

TEST(VisualZone, NomDifferentRendLaCarteIncoherente) {
    Fixture f;
    auto id = f.synth.randomIdentity();
    id.surname = "Kettani";
    const cv::Mat card = f.synth.renderCard(id, mrz::compose(id));
    auto doc = documentFor(id);
    doc.surname = "MOREAU";  // MRZ et recto ne parlent pas de la même personne
    const auto check = crossCheck(doc, card, f.layout, f.reader);
    EXPECT_EQ(field(check, "nom").status, VisualStatus::Mismatch);
    EXPECT_FALSE(check.consistent());
}

TEST(VisualZone, ModeleLimiteASonEtat) {
    const auto layout = VisualTemplate::load(CARDSENSE_FONT "/templates/uto_carte_identite.json");
    mrz::Document doc;
    doc.documentCode = "ID";
    doc.issuingState = "FRA";
    EXPECT_FALSE(layout.appliesTo(doc));
}
