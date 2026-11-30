import hashlib
import html
import re

import streamlit as st
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification


# ============================================================
# PLANTSCAN - KONFIGURATION
# ============================================================

MODEL_ID = "domai-tb/OpenPlants-Identification-ViT-Base-Patch16-224"

st.set_page_config(
    page_title="PlantScan | Dein Pflanzenhelfer",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "view": None,
    "plant_results": None,
    "image_hash": None,
    "analysis_error": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# DESIGN & CSS
# ============================================================

st.markdown("""
<style>
    .stApp {
        background: 
            radial-gradient(circle at center, rgba(235, 245, 230, 0.95) 30%, rgba(200, 225, 195, 0.8) 70%, rgba(160, 200, 150, 0.6) 100%),
            url('https://images.unsplash.com/photo-1518531933037-91b2f5f229cc?q=80&w=1600&auto=format&fit=crop') center center / cover no-repeat fixed;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 900px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    .top-header-row {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 4px;
    }

    .logo-svg {
        width: 54px;
        height: 54px;
        flex-shrink: 0;
    }

    .main-title {
        color: #163b22;
        font-size: 48px;
        font-weight: 800;
        letter-spacing: -1.5px;
        margin: 0;
        line-height: 1;
    }

    .subtitle {
        color: #3d5a42;
        font-size: 16px;
        margin-bottom: 24px;
        margin-top: 4px;
        font-weight: 500;
    }

    .hero {
        background: 
            linear-gradient(90deg, rgba(15, 48, 22, 0.95) 0%, rgba(20, 58, 28, 0.82) 55%, rgba(20, 58, 28, 0.3) 100%),
            url('https://images.unsplash.com/photo-1542273917363-3b1817f69a2d?q=80&w=1200&auto=format&fit=crop');
        background-size: cover;
        background-position: center;
        padding: 38px 42px;
        border-radius: 22px;
        color: white;
        margin: 10px 0 26px 0;
        box-shadow: 0 12px 32px rgba(20, 55, 30, 0.16);
    }

    .hero h2 {
        color: white !important;
        font-size: 27px;
        margin-top: 0;
        margin-bottom: 10px;
        font-weight: 700;
    }

    .hero p {
        color: #e6f2e8;
        font-size: 15px;
        line-height: 1.55;
        margin: 0;
        max-width: 480px;
    }

    .card-container {
        background: rgba(250, 252, 247, 0.94);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.9);
        border-radius: 22px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 8px 28px rgba(25, 65, 35, 0.08);
    }

    .card-header {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 6px;
    }

    .card-icon-box {
        background: #e4ede0;
        width: 44px;
        height: 44px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        color: #163b22;
    }

    .card-title {
        color: #163b22;
        font-size: 21px;
        font-weight: 700;
        margin: 0;
    }

    .card-desc {
        color: #4f6652;
        font-size: 15px;
        margin-bottom: 18px;
        margin-left: 58px;
    }

    .step-row {
        display: flex;
        align-items: center;
        gap: 14px;
        margin: 12px 0;
        color: #243f28;
        font-size: 15px;
        font-weight: 500;
    }

    .step-badge {
        background-color: #266b38;
        color: white;
        width: 24px;
        height: 24px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 13px;
        font-weight: 700;
        flex-shrink: 0;
    }

    div[data-testid="stFileUploader"] {
        background: rgba(243, 247, 239, 0.8);
        border: 1.5px dashed #9eb59a;
        border-radius: 16px;
        padding: 12px;
    }
    div[data-testid="stFileUploader"] section {
        padding: 14px;
    }

    .section-heading {
        color: #163b22;
        font-size: 24px;
        font-weight: 800;
        margin: 25px 0 15px 0;
    }

    .result-name {
        color: #163b22;
        font-size: 26px;
        font-weight: 800;
    }

    .muted {
        color: #657a68;
        font-size: 13px;
    }

    div.stButton > button {
        background: #266b38;
        color: white;
        border: none;
        border-radius: 12px;
        min-height: 46px;
        font-weight: 700;
        transition: all 0.2s ease;
    }

    div.stButton > button:hover {
        background: #163b22;
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(22, 59, 34, 0.2);
    }

    div[data-testid="stMetric"] {
        background: rgba(250, 252, 247, 0.94);
        border: 1px solid #dcebd8;
        border-radius: 14px;
        padding: 14px;
    }

    hr {
        border-color: #d2e0ce;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODELL LADEN
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


# ============================================================
# SPEZIFISCHE PFLANZEN-DATENBANK
# ============================================================

PLANT_INFO = {
    "monstera deliciosa": {
        "name": "Monstera (Fensterblatt)",
        "description": "Die Monstera deliciosa stammt aus den tropischen Regenwäldern Mittel- und Südamerikas. Sie ist weltberühmt für ihre großen, dunkelgrünen und tief eingeschnittenen Blätter, die in freier Natur Sonnenlicht und Regenwasser in tiefere Waldbereiche durchlassen. Als Zimmerpflanze wächst sie stark kletternd und bildet Luftwurzeln.",
        "care": "• Standort: Helles bis halbschattiges Plätzchen ohne direkte grelle Mittagssonne.\n• Gießen: Obere Erdschicht (2–3 cm) vor jedem Gießen antrocknen lassen. Staunässe unbedingt vermeiden.\n• Temperatur & Luft: 18–25 °C und regelmäßiges Besprühen oder Abwischen der Blätter mit kalkarmem Wasser.",
    },
    "sansevieria trifasciata": {
        "name": "Bogenhanf (Sansevieria)",
        "description": "Der Bogenhanf stammt aus den trockenen Regionen Westafrikas und speichert Wasser in seinen dickfleischigen, aufrecht stehenden Blättern. Er gilt als extrem robuste Zimmerpflanze und natürlicher Luftreiniger.",
        "care": "• Standort: Von sonnig bis schattig flexibel einsetzbar.\n• Gießen: Äußerst sparsam. Die Erde vor dem nächsten Wässern komplett austrocknen lassen.\n• Besonderheit: Verzeiht wochenlange Trockenheit problemlos.",
    },
    "chlorophytum comosum": {
        "name": "Grünlilie",
        "description": "Ein unkomplizierter Haushaltsklassiker aus Südafrika mit schmalen, grün-weiß gestreiften Blättern. An langen Ausläufern bildet sie kleine Tochterpflanzen (Ableger) zur einfachen Vermehrung.",
        "care": "• Standort: Hell bis halbschattig, keine pralle Mittagssonne.\n• Gießen: Gleichmäßig feucht halten; im Sommer regelmäßig, im Winter sparsamer.\n• Düngung: Von März bis August alle zwei Wochen leicht düngen.",
    },
    "aloe vera": {
        "name": "Aloe vera",
        "description": "Eine sukkulente Heilpflanze aus der Familie der Affodillgewächse mit dicken Rosettenblättern, deren inneres Gel feuchtigkeitsspendend und kühlend wirkt.",
        "care": "• Standort: Vollsonnig, warm und luftig (Südfenster).\n• Gießen: Sehr sparsam in durchlässigem Kakteensubstrat. Staunässe führt schnell zu Wurzelfäule.",
    },
    "zamioculcas zamiifolia": {
        "name": "Glücksfeder",
        "description": "Stammt aus Ostafrika und besitzt glänzende, dunkelgrüne Fiederblätter an kräftigen Stielen sowie unterirdische Speicherknollen für lange Trockenperioden.",
        "care": "• Standort: Extrem flexibel, toleriert auch dunklere Ecken im Raum.\n• Gießen: Erst gießen, wenn die Erde komplett trocken ist.",
    },
    "epipremnum aureum": {
        "name": "Efeutute",
        "description": "Eine wüchsige Kletter- und Ampelpflanze mit herzförmigen, oft gelb oder weiß panaschierten Blättern, die schnell an Rankhilfen oder Regalen entlangwächst.",
        "care": "• Standort: Hell bis halbschattig ohne direkte Sonne.\n• Gießen: Mäßig feucht halten, Oberfläche vor dem Wässern antrocknen lassen.",
    },
    "ficus elastica": {
        "name": "Gummibaum",
        "description": "Imponiert durch große, lederartige, dunkelgrüne Blätter und wächst bei guter Pflege im Zimmer zu einem stattlichen kleinen Baum heran.",
        "care": "• Standort: Sehr hell, gerne mit sanfter Morgen- oder Abendsonne.\n• Gießen: Mäßig mit kalkarmem Wasser gießen; Staunässe vermeiden.",
    },
    "ficus lyrata": {
        "name": "Geigenfeige",
        "description": "Verdankt ihren Namen den großen, geigenförmigen Blättern mit markanten hellerleuchteten Blattadern. Stammt aus dem tropischen Westafrika.",
        "care": "• Standort: Sehr hell, geschützt vor Zugluft und Temperaturschwankungen.\n• Gießen: Gleichmäßig leicht feucht halten, niemals austrocknen oder vernässen lassen.",
    },
    "spathiphyllum wallisii": {
        "name": "Einblatt",
        "description": "Zeichnet sich durch sattgrüne Blätter und elegante weiße Hochblätter aus, die rund um den Blütenkolben stehen.",
        "care": "• Standort: Halbschattig bis hell, keine direkte Sonne.\n• Gießen: Hoher Wasserbedarf, Erde stets leicht feucht halten; hängende Blätter zeigen akuten Durst an.",
    },
    "dracaena marginata": {
        "name": "Drachenbaum",
        "description": "Erinnert optisch an eine Palme mit schlanken, verholzten Stämmen und schopfartigen Blättern mit rötlichem Rand.",
        "care": "• Standort: Hell bis halbschattig.\n• Gießen: Mäßig gießen, Erde zwischendurch gut abtrocknen lassen.",
    },
    "crassula ovata": {
        "name": "Geldbaum",
        "description": "Klassische Sukkulente aus Südafrika mit dicken, ovalen Blättern und verholzendem Stamm.",
        "care": "• Standort: Sonnig und warm.\n• Gießen: Sparsam, erst bei vollständig trockener Erde.",
    },
    "yucca elephantipes": {
        "name": "Yucca-Palme",
        "description": "Besitzt einen kräftigen Stamm und lange, steif-spitze Blätter. Extrem widerstandsfähig gegenüber trockener Raumluft.",
        "care": "• Standort: Maximal hell, vollsonnig.\n• Gießen: Mäßig gießen, im Winter deutlich reduzieren.",
    },
    "quercus robur": {
        "name": "Stiel-Eiche",
        "description": "Majestätischer heimischer Laubbaum mit gelappten Blättern und Eicheln, der mehrere Hundert Jahre alt werden kann.",
        "care": "• Standort: Ausschließlich im Freien an vollsonnigen Plätzen.\n• Boden: Tiefgründig, nährstoffreich und frisch.",
    },
    "fagus sylvatica": {
        "name": "Rot-Buche",
        "description": "Prägt als dominanter Laubbaum mit glatter, silbergrauer Rinde weite Teile der mitteleuropäischen Wälder.",
        "care": "• Standort: Als Park- oder Waldbaum im Freien.\n• Boden: Frische, nährstoff- und kalkhaltige Böden.",
    },
    "betula pendula": {
        "name": "Sand-Birke",
        "description": "Sofort an der leuchtend weißen Rinde und den elegant hängenden Zweigen erkennbar. Ein anspruchsloser Pionierbaum.",
        "care": "• Standort: Volle Sonne.\n• Boden: Kommt selbst mit mageren Sandböden gut zurecht.",
    },
    "acer pseudoplatanus": {
        "name": "Berg-Ahorn",
        "description": "Stattlicher Laubbaum mit großen fünfzipfeligen Blättern und typischen geflügelten Spaltfrüchten.",
        "care": "• Standort: Sonnig bis halbschattig im Freien.\n• Boden: Tiefgründig und feucht.",
    },
    "pinus sylvestris": {
        "name": "Wald-Kiefer",
        "description": "Immergrüner Nadelbaum mit rotbrauner, abblätternder Rinde im oberen Stammbereich und paarweise stehenden Nadeln.",
        "care": "• Standort: Volle Sonne und luftiger Platz.\n• Boden: Anspruchslos, verträgt auch trockene Sandböden.",
    },
    "picea abies": {
        "name": "Gemeine Fichte",
        "description": "Der in Deutschland weit verbreitete Nadelbaum mit flachwurzelndem System und hängenden Zapfen.",
        "care": "• Standort: Kühle, feuchtere Freilandstandorte.\n• Boden: Frisch bis feucht, leicht sauer.",
    },
    "taraxacum officinale": {
        "name": "Wiesen-Löwenzahn",
        "description": "Heimische Wildpflanze mit gezähnten Blättern, milchigem Stängelsaft, gelben Blütenkörben und Pusteblumen-Samen.",
        "care": "• Standort: Sonnig auf Wiesen und Rasenflächen.\n• Hinweis: Anspruchslose Wildstaude und wichtige frühe Bienenweide.",
    },
    "bellis perennis": {
        "name": "Gänseblümchen",
        "description": "Zarte heimische Wiesenblume mit weiß-rosa Strahlenblüten, die sich nachts und bei Regen schließen.",
        "care": "• Standort: Sonnige Rasenflächen.\n• Pflege: Extrem schnittverträglich und winterhart.",
    },
    "urtica dioica": {
        "name": "Große Brennnessel",
        "description": "Heimische Wildpflanze mit feinen Brennhaaren an Stängeln und Blättern. Wertvolle Futterpflanze für viele Schmetterlingsraupen.",
        "care": "• Standort: Stickstoffreiche Standorte an Waldrändern, Zäunen und Gärten.\n• Hinweis: Zeigerpflanze für nährstoffreiche Böden.",
    },
    "rosa canina": {
        "name": "Hunds-Rose",
        "description": "Heimischer Wildstrauch mit bestachelten Trieben, zartrosa Blüten im Frühsommer und vitaminreichen roten Hagebutten im Herbst.",
        "care": "• Standort: Sonnig bis halbschattig im Garten oder als Wildhecke.\n• Pflege: Sehr robust und schnittverträglich.",
    },
    "arundina graminifolia": {
        "name": "Bambus-Orchidee",
        "description": "Asiatische Erdorchidee mit schlanken, bambusähnlichen Stängeln, grasartigen Blättern und auffälligen weiß-rosa Blüten mit purpurroter Lippe.",
        "care": "• Standort: Sehr hell bis sonnig, hohe Luftfeuchtigkeit.\n• Gießen: Substrat gleichmäßig feucht halten, niemals komplett austrocknen lassen, aber Staunässe vermeiden.",
    },
    "heracleum mantegazzianum": {
        "name": "Riesenbärenklau (Herkulesstaude)",
        "description": "Invasive, bis zu 4 Meter hohe Staude aus dem Kaukasus mit riesigen weißen Doldenblüten, tief eingeschnittenen Blättern und hohlen, rot gefleckten Stängeln.",
        "care": "• Standort: Verwildert an Gewässerufern, Wiesen und Waldrändern.\n• Warnung: Keinesfalls anpflanzen oder ungeschützt berühren – der Pflanzensaft verursacht bei Sonnenlicht schwerste Verbrennungen!",
    },
    "conium maculatum": {
        "name": "Gefleckter Schierling",
        "description": "Zweijährige heimische Wildpflanze aus der Familie der Doldenblütler mit kahlem, unten rotbraun geflecktem Stängel und unangenehmem Geruch beim Zerreiben.",
        "care": "• Standort: Wegränder, Schuttplätze und Uferbereiche.\n• Warnung: In allen Teilen tödlich giftig – niemals anfassen oder verwechseln!",
    },
    "aconitum napellus": {
        "name": "Blauer Eisenhut",
        "description": "Heimische Gebirgs- und Gartenstaude mit tiefblauen, helmförmigen Blüten in aufrechten Trauben. Gilt als die giftigste Pflanze Europas.",
        "care": "• Standort: Halbschattig bis sonnig auf frischen, humosen Böden.\n• Warnung: Schon geringste Mengen des Gifts Aconitin können über die Haut oder beim Verzehr tödlich wirken!",
    },
    "atropa belladonna": {
        "name": "Schwarze Tollkirsche",
        "description": "Buschige heimische Waldpflanze mit braun-violetten Glockenblüten und glänzend schwarzen, kirschgroßen Beeren.",
        "care": "• Standort: Lichtungen und Waldränder auf kalkhaltigen Böden.\n• Warnung: Hochgiftig! Bereits wenige Beeren können für Kinder tödlich sein.",
    },
    "taxus baccata": {
        "name": "Europäische Eibe",
        "description": "Immergrüner Nadelbaum mit flachen, dunkelgrünen Nadeln und roten, becherförmigen Samenmänteln im Herbst.",
        "care": "• Standort: Sonnig bis tiefschattig, extrem schnittverträglich.\n• Warnung: Alle Pflanzenteile (außer dem roten Fruchtfleisch, aber inklusive des darin liegenden Kerns) sind stark giftig!",
    },
    "digitalis purpurea": {
        "name": "Roter Fingerhut",
        "description": "Zweijährige Wald- und Gartenstaude mit hohen Blütenständen aus purpurroten, innen gefleckten Glockenblüten.",
        "care": "• Standort: Halbschattig auf leicht sauren, humosen Böden.\n• Warnung: Enthält hochwirksame Herzglykoside – stark giftig bei Verzehr!",
    },
    "convallaria majalis": {
        "name": "Maiglöckchen",
        "description": "Ausdauernde Waldpflanze mit zwei großen, breit-lanzettlichen Blättern und duftenden weißen Glockenblüten im Mai.",
        "care": "• Standort: Halbschattig bis schattig unter Gehölzen.\n• Warnung: Alle Pflanzenteile sind stark giftig; Verwechslungsgefahr mit Bärlauch!",
    },
}


# ============================================================
# GIFTIGKEITS-DATENBANK
# ============================================================

TOXICITY_INFO = {
    "monstera deliciosa": {
        "details": "Enthält Calciumoxalat-Kristalle. Verursacht brennendes Gefühl im Mund und Schleimhautreizungen.",
        "audience": "Menschen und Haustiere (Hunde, Katzen)",
    },
    "sansevieria trifasciata": {
        "details": "Enthält Saponine. Führt bei Haustieren zu Erbrechen und starkem Speichelfluss.",
        "audience": "Insbesondere Haustiere",
    },
    "aloe vera": {
        "details": "Enthält Aloin in der Blatthaut, wirkt stark abführend und reizend auf den Darm.",
        "audience": "Menschen und Haustiere",
    },
    "zamioculcas zamiifolia": {
        "details": "Enthält Calciumoxalat-Kristalle, führt zu Schwellungen im Rachen und starkem Speichelfluss.",
        "audience": "Menschen und Haustiere",
    },
    "epipremnum aureum": {
        "details": "Enthält Calciumoxalat-Nadeln, ruft sofortige Schleimhautschwellungen hervor.",
        "audience": "Menschen und Haustiere",
    },
    "ficus elastica": {
        "details": "Der weiße Milchsaft enthält reizende Enzyme, die zu Hautentzündungen und Allergien führen können.",
        "audience": "Menschen und Haustiere",
    },
    "spathiphyllum wallisii": {
        "details": "Enthält Calciumoxalat, bewirkt starkes Brennen im Mund und Schluckbeschwerden.",
        "audience": "Menschen und Haustiere",
    },
    "urtica dioica": {
        "details": "Brennhaare enthalten Histamin und Ameisensäure – führt bei Berührung zu schmerzhaftem Hautreiz.",
        "audience": "Menschen und Tiere",
    },
    "arundina graminifolia": {
        "details": "Für die Bambus-Orchidee sind keine giftigen Inhaltsstoffe bekannt. Gilt als unbedenklich.",
        "audience": "Keine Giftstoffe bekannt",
    },
    "heracleum mantegazzianum": {
        "details": "EXTREME GEFAHR! Der Pflanzensaft enthält Furanocumarine. Bei Hautkontakt und Sonnenlicht (UV-Strahlung) entstehen schwerste Verbrennungen 2. und 3. Grades mit Blasenbildung und Narben.",
        "audience": "Menschen und alle Tiere (Höchste Warnstufe!)",
    },
    "conium maculatum": {
        "details": "LEBENSGEFAHR! Enthält das Nervengift Coniin. Führt zu aufsteigenden Lähmungen und Atemstillstand.",
        "audience": "Menschen und alle Tiere (Tödlich giftig!)",
    },
    "aconitum napellus": {
        "details": "LEBENSGEFAHR! Enthält Aconitin – eines der stärksten Pflanzengifte Europas. Kann bereits über Hautkontakt oder geringste Mengen beim Verzehr zu Herzstillstand führen.",
        "audience": "Menschen und alle Tiere (Tödlich giftig!)",
    },
    "atropa belladonna": {
        "details": "LEBENSGEFAHR! Enthält Atropin und Scopolamin. Führt zu Herzrasen, Halluzinationen, Atemlähmung und Tod.",
        "audience": "Menschen und alle Tiere (Tödlich giftig!)",
    },
    "taxus baccata": {
        "details": "SEHR STARK GIFTIG! Enthält Taxin in Nadeln, Rinde und Samen. Führt zu schweren Herzrhythmusstörungen.",
        "audience": "Menschen und Tiere (besonders Pferde und Hunde)",
    },
    "digitalis purpurea": {
        "details": "SEHR STARK GIFTIG! Enthält Digitoxin und andere Herzglykoside. Führt zu Übelkeit, Sehstörungen und Herzstillstand.",
        "audience": "Menschen und alle Tiere",
    },
    "convallaria majalis": {
        "details": "STARK GIFTIG! Enthält Convallatoxin. Führt zu Übelkeit, Durchfall, Schwindel und Herzrhythmusstörungen.",
        "audience": "Menschen und Haustiere",
    },
}


# ============================================================
# SYNONYME & DEUTSCHE NAMEN ZUORDNUNG
# ============================================================

PLANT_ALIASES = {
    "monstera": "monstera deliciosa",
    "fensterblatt": "monstera deliciosa",
    "sansevieria": "sansevieria trifasciata",
    "bogenhanf": "sansevieria trifasciata",
    "gruenlilie": "chlorophytum comosum",
    "grünlilie": "chlorophytum comosum",
    "gluecksfeder": "zamioculcas zamiifolia",
    "glücksfeder": "zamioculcas zamiifolia",
    "efeutute": "epipremnum aureum",
    "gummibaum": "ficus elastica",
    "geigenfeige": "ficus lyrata",
    "einblatt": "spathiphyllum wallisii",
    "drachenbaum": "dracaena marginata",
    "geldbaum": "crassula ovata",
    "yucca palme": "yucca elephantipes",
    "yucca": "yucca elephantipes",
    "eiche": "quercus robur",
    "stieleiche": "quercus robur",
    "buche": "fagus sylvatica",
    "rotbuche": "fagus sylvatica",
    "birke": "betula pendula",
    "ahorn": "acer pseudoplatanus",
    "kiefer": "pinus sylvestris",
    "fichte": "picea abies",
    "loewenzahn": "taraxacum officinale",
    "löwenzahn": "taraxacum officinale",
    "gaensebluemchen": "bellis perennis",
    "gänseblümchen": "bellis perennis",
    "brennnessel": "urtica dioica",
    "rose": "rosa canina",
    "hagebutte": "rosa canina",
    "arundina graminifolia": "arundina graminifolia",
    "bambus orchidee": "arundina graminifolia",
    "riesenbärenklau": "heracleum mantegazzianum",
    "riesenbaerenklau": "heracleum mantegazzianum",
    "heraklesstaude": "heracleum mantegazzianum",
    "herkulesstaude": "heracleum mantegazzianum",
    "bärenklau": "heracleum mantegazzianum",
    "heracleum": "heracleum mantegazzianum",
    "schierling": "conium maculatum",
    "eisenhut": "aconitum napellus",
    "tollkirsche": "atropa belladonna",
    "eibe": "taxus baccata",
    "fingerhut": "digitalis purpurea",
    "maiglöckchen": "convallaria majalis",
}


# ============================================================
# GATTUNGSSPEZIFISCHE PROFILE (DAMIT JEDE ART ANDERS IST)
# ============================================================

GENUS_PROFILES = {
    "orchid": (
        "Aufsitzer- oder Erdorchidee mit spezialisierten Luft- oder Speicherwurzeln und oft auffälligen Blütenlippen.",
        "• Standort: Sehr hell, aber vor direkter Mittagssonne geschützt.\n• Gießen: Alle 7–10 Tage in kalkarmem Wasser tauchen und gut abtropfen lassen; grobe Orchideenrinde verwenden."
    ),
    "phalaenopsis": (
        "Tropische Nachtfalter-Orchidee mit fleischigen Blättern und langen Blütenrispen.",
        "• Standort: Ost- oder Westfenster ohne grelle Sonne.\n• Gießen: Nur tauchen, wenn die Wurzeln silbrig-grau erscheinen; kein Wasser im Blattherz stehen lassen."
    ),
    "dendrobium": (
        "Epiphytische Orchideengattung mit verdickten Sprossachsen (Bulben) zur Wasserspeicherung.",
        "• Standort: Hell und luftig bei 18–24 °C.\n• Gießen: Während des Wachstums regelmäßig wässern, nach der Blüte eine kühlere Ruhephase einhalten."
    ),
    "fern": (
        "Sporenpflanze mit gefiederten Wedeln, die schattige und luftfeuchte Waldstandorte bevorzugt.",
        "• Standort: Halbschattig bis schattig ohne direkte Sonne.\n• Gießen: Wurzelballen stets gleichmäßig feucht halten und Blätter regelmäßig besprühen."
    ),
    "nephrolepis": (
        "Tropischer Schwertfarn mit dicht überhängenden, zart gefiederten Wedeln.",
        "• Standort: Hell bis halbschattig bei hoher Luftfeuchtigkeit.\n• Gießen: Regelmäßig mit weichem, zimmerwarmem Wasser gießen; Ballen nicht austrocknen lassen."
    ),
    "palm": (
        "Palmengewächs mit unverzweigtem Stamm und fächer- oder fiederförmigen Wedeln.",
        "• Standort: Hell bis halbschattig ohne Zugluft.\n• Gießen: Mäßig feucht halten, im Winter deutlich weniger gießen; braune Blattspitzen weisen auf trockene Luft hin."
    ),
    "chamaedorea": (
        "Kompakte Bergpalme aus den Regenwäldern Mittelamerikas mit fein gefiederten Wedeln.",
        "• Standort: Halbschattig bis hell, verträgt auch weniger Licht.\n• Gießen: Erde leicht feucht halten und gelegentlich mit kalkarmem Wasser besprühen."
    ),
    "cactus": (
        "Stammsukkulente aus trockenen Regionen mit Dornen statt Blättern zur Reduzierung der Verdunstung.",
        "• Standort: Vollsonnig und warm am Südfenster.\n• Gießen: Im Sommer durchdringend gießen und komplett abtrocknen lassen; im Winter kühl (8–12 °C) fast trocken halten."
    ),
    "opuntia": (
        "Feigenkaktus mit flachen, scheibenförmigen Sprossgliedern und feinen Widerhaken-Borsten (Glochiden).",
        "• Standort: Maximal sonnig und trocken.\n• Gießen: Sehr sparsam in mineralischem Substrat; Staunässe führt sofort zu Fäulnis."
    ),
    "echeveria": (
        "Rosettenbildende Sukkulente mit dickfleischigen, oft bereiften Blättern zur Wasserspeicherung.",
        "• Standort: Sehr hell und sonnig.\n• Gießen: Direkt auf die Erde gießen (nicht in die Blattrosette), Substrat zwischen den Gaben vollständig trocknen lassen."
    ),
    "sedum": (
        "Fetthenne bzw. Mauerpfeffer – robuste Sukkulente für Steingärten, Dächer oder sonnige Fensterbänke.",
        "• Standort: Vollsonnig und durchlässig.\n• Gießen: Sehr gering; kommt auch mit längeren Trockenphasen im Freien problemlos zurecht."
    ),
    "begonia": (
        "Blatt- oder Blühbegonie mit oft asymmetrischen, dekorativ gezeichneten Blättern.",
        "• Standort: Hell bis halbschattig ohne direkte Sonne.\n• Gießen: Gleichmäßig leicht feucht halten, Blätter nicht benetzen (Mehltaugefahr)."
    ),
    "calathea": (
        "Korbmarante aus dem südamerikanischen Regenwald, deren gemusterte Blätter sich abends nach oben falten.",
        "• Standort: Halbschattig und warm bei hoher Luftfeuchtigkeit.\n• Gießen: Ausschließlich weiches, kalkarmes Wasser verwenden und Erde leicht feucht halten."
    ),
    "philodendron": (
        "Tropischer Baumfreund aus der Familie der Aronstabgewächse mit vielgestaltigen Blattformen.",
        "• Standort: Hell bis halbschattig ohne pralle Mittagssonne.\n• Gießen: Obere Erdschicht antrocknen lassen, dann mäßig gießen; kletternden Arten einen Moosstab anbieten."
    ),
    "anthurium": (
        "Flamingoblume mit glänzenden, herzförmigen Blättern und auffälligen Hochblättern.",
        "• Standort: Hell und warm, aber ohne direkte Sonneneinstrahlung.\n• Gießen: Mit kalkarmem Wasser gleichmäßig feucht halten und hohe Luftfeuchtigkeit sicherstellen."
    ),
    "lavandula": (
        "Mediterraner Halbstrauch mit duftenden, graufilzigen Blättern und violetten Blütenähren.",
        "• Standort: Vollsonnig, warm und windgeschützt.\n• Gießen: Sparsam auf kalkhaltigem, magerem Boden; nach der Blüte um etwa ein Drittel zurückschneiden."
    ),
    "hydrangea": (
        "Hortensie mit großen, ball- oder tellerförmigen Blütenständen, deren Farbe vom pH-Wert des Bodens abhängt.",
        "• Standort: Halbschattig bis sonnig im Freien.\n• Gießen: Hoher Wasserbedarf an warmen Tagen; idealerweise mit Regenwasser gießen."
    ),
    "pelargonium": (
        "Geranie bzw. Pelargonie – sonnenhungrige Balkon- und Kübelpflanze mit reicher Sommerblüte.",
        "• Standort: Sonnig und luftig.\n• Gießen: Regelmäßig gießen und wöchentlich mit Blühpflanzendünger versorgen; Verblühtes ausputzen."
    ),
    "tulipa": (
        "Frühjahrsblühendes Zwiebelgewächs mit kelchförmigen Blüten in vielfältigen Farben.",
        "• Standort: Sonnig im Beet oder Kübel.\n• Gießen: Während des Austriebs mäßig feucht halten; nach dem Einziehen der Blätter im Sommer trocken ruhen lassen."
    ),
    "rosa": (
        "Rosengewächs mit bestachelten Trieben und duftenden, vielblättrigen Blüten.",
        "• Standort: Sonnig und luftig für schnelles Abtrocknen der Blätter.\n• Gießen: Tiefgründig direkt an den Wurzelbereich gießen, im Frühjahr kräftig zurückschneiden und düngen."
    ),
    "acer": (
        "Ahorngewächs mit handförmig gelappten Blättern und paarweise geflügelten Früchten.",
        "• Standort: Sonnig bis halbschattig im Garten oder Park.\n• Boden: Frischer, nährstoffreicher und gut durchlässiger Gartenboden."
    ),
    "quercus": (
        "Eichenart mit wechselständigen, meist gelappten Blättern und Eicheln als Früchten.",
        "• Standort: Vollsonnig mit viel Platz zur Kronenentwicklung.\n• Boden: Tiefgründig und nährstoffreich; junge Bäume in Trockenphasen wässern."
    ),
    "pinus": (
        "Kieferngewächs mit büschelweise angeordneten Nadeln und verholzenden Zapfen.",
        "• Standort: Vollsonnig und luftig.\n• Boden: Durchlässig, sandig bis steinig; keine Staunässe."
    ),
}


# ============================================================
# HILFSFUNKTIONEN
# ============================================================

def normalize_name(name):
    name = str(name).lower().strip()
    name = name.replace("_", " ").replace("-", " ")
    name = re.sub(r"[^a-z0-9äöüß ]", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def find_database_entry(label, database):
    normalized = normalize_name(label)

    if normalized in database:
        return database[normalized]

    for alias in sorted(PLANT_ALIASES, key=len, reverse=True):
        if alias in normalized:
            canonical_name = PLANT_ALIASES[alias]
            if canonical_name in database:
                return database[canonical_name]

    for key in sorted(database, key=len, reverse=True):
        if key in normalized:
            return database[key]

    return None


def get_plant_information(label):
    result = find_database_entry(label, PLANT_INFO)
    if result:
        return result

    clean_name = label.replace("_", " ").strip()
    display_name = clean_name.capitalize()
    normalized = normalize_name(label)
    parts = normalized.split()
    genus = parts[0] if parts else normalized
    species = parts[1] if len(parts) > 1 else ""

    # 1. Abgleich mit Gattung/Schlüsselwort
    for keyword, (trait_desc, care_text) in GENUS_PROFILES.items():
        if keyword in normalized:
            species_note = f" (Art-Epitheton: '{species}')" if species else ""
            return {
                "name": display_name,
                "description": f"{display_name} gehört zur botanischen Gruppe '{genus.capitalize()}'{species_note}. {trait_desc}",
                "care": care_text,
            }

    # 2. Deterministische, botanisch abgeleitete Beschreibung anhand der Art-Merkmale
    epithet_traits = {
        "officinalis": ("traditionell als Heil- oder Gewürzpflanze genutzte Art", "Sonniger bis halbschattiger Gartenstandort auf gut durchlässigem Boden; mäßig gießen."),
        "sylvatica": ("an Wald- und Gehölzränder angepasste Art", "Halbschattiger, humoser und leicht feuchter Standort ohne pralle Mittagshitze."),
        "vulgaris": ("weit verbreitete, anpassungsfähige Wild- oder Kulturart", "Unkomplizierter, heller Standort; mäßig gießen und Staunässe vermeiden."),
        "pratensis": ("typische Wiesen- und Freilandart", "Vollsonniger, luftiger Standort; in Trockenperioden bedarfsgerecht wässern."),
        "palustris": ("feuchtigkeitsliebende Sumpf- oder Uferart", "Heller Standort mit dauerhaft feuchtem bis nassem Substrat."),
        "alpina": ("an kühle, lichtreiche Gebirgslagen angepasste Polster- oder Gebirgsart", "Sehr heller, luftiger Standort mit stark drainiertem, steinigem Substrat; Staunässe strikt vermeiden."),
        "maritima": ("salz- und windtolerante Küstenart", "Vollsonniger, windoffener Platz auf sandigem, gut durchlässigem Boden; sparsam gießen."),
        "arvensis": ("auf offenen Äckern und Säumen heimische ein- bis mehrjährige Art", "Sonniger Standort auf lockerem Boden; geringer Pflege- und Wasserbedarf."),
        "nemorosa": ("lichte Laubwälder bevorzugende Frühlings- oder Schattenart", "Halbschattiger Platz unter Gehölzen auf humosem, frischem Boden."),
        "aquatica": ("im oder direkt am Wasser wachsende Sumpfpflanze", "Sehr heller Standort mit hohem Wasserbedarf bzw. dauerhaft nassem Wurzelbereich."),
        "scandens": ("kletternde oder rankende Wuchsform", "Heller Standort mit Kletterhilfe; gleichmäßig mäßig feucht halten."),
        "repens": ("kriechende, bodendeckende Wuchsform", "Sonnig bis halbschattig; während des Anwachsens feucht halten, später sehr robust."),
        "variegata": ("Sorte mit panaschierten (mehrfarbig gemusterten) Blättern", "Sehr heller Standort ohne pralle Mittagssonne, damit die Blattzeichnung erhalten bleibt; mäßig gießen."),
        "purpurea": ("Art mit charakteristischer purpur- oder violettfarbener Blüten- oder Blattfärbung", "Heller bis sonniger Standort für kräftige Ausfärbung; mäßig feucht halten."),
        "alba": ("Art mit auffällig weißen Blüten oder hell behaarten Blättern", "Heller bis sonniger Standort; gleichmäßig gießen und Staunässe vermeiden."),
        "nana": ("kompakt und niedrig wachsende Zwergform", "Heller Platz im Topf oder Vordergrund des Beetes; vorsichtig gießen, da kleine Wurzelballen schneller vernässen."),
        "gigantea": ("besonders großwüchsige Art mit hohem Platz- und Nährstoffbedarf", "Geräumiger, heller Standort; während der Wachstumsphase regelmäßig gießen und düngen."),
    }

    for epithet, (trait, care_hint) in epithet_traits.items():
        if epithet in normalized:
            return {
                "name": display_name,
                "description": f"{display_name} ist eine {trait} innerhalb der Gattung {genus.capitalize()}.",
                "care": f"• Standort & Boden: {care_hint}\n• Allgemeiner Hinweis: Wurzelballen regelmäßig prüfen und stehende Nässe im Untersetzer vermeiden.",
            }

    # 3. Individueller Fallback auf Basis von Gattung & Artname (kein identischer Standardtext mehr)
    habitat_variants = [
        ("krautige Blütenpflanze", "Heller bis sonniger Standort; Erde zwischen den Wassergaben leicht antrocknen lassen."),
        ("ausdauernde Staude oder Gehölzart", "Sonniger bis halbschattiger Platz auf humosem, durchlässigem Substrat; mäßig gießen."),
        ("wärmeliebende Kultur- oder Wildart", "Lichtreicher, geschützter Standort ohne kalte Zugluft; sparsam bis mäßig wässern."),
        ("blattbetonte Grün- oder Schattenart", "Halbschattiger bis heller Standort ohne grelle Mittagssonne; gleichmäßig leicht feucht halten."),
    ]
    variant_index = sum(ord(c) for c in normalized) % len(habitat_variants)
    habit_desc, habit_care = habitat_variants[variant_index]

    species_label = f" (Art: {species})" if species else ""
    return {
        "name": display_name,
        "description": f"{display_name} gehört zur botanischen Gattung {genus.capitalize()}{species_label} und ist eine {habit_desc} mit eigenen Ansprüchen an Licht und Wasserhaushalt.",
        "care": f"• Empfehlung für {display_name}: {habit_care}\n• Düngung: In der Hauptwachstumszeit von Frühjahr bis Spätsommer alle 2–4 Wochen schwach düngen.",
    }


def get_toxicity_information(label):
    result = find_database_entry(label, TOXICITY_INFO)
    if result:
        return {"known": True, "details": result["details"], "audience": result["audience"]}

    lower_l = normalize_name(label)
    toxic_genera = {
        "heracleum": ("EXTREME GEFAHR! Bärenklau-Art: Der Saft enthält phototoxische Furanocumarine und verursacht bei Sonnenlicht schwerste Verbrennungen!", "Menschen und alle Tiere (Höchste Warnstufe!)"),
        "aconitum": ("LEBENSGEFAHR! Eisenhut-Art: Enthält hochgiftiges Aconitin – schon Hautkontakt oder geringste Mengen können tödlich sein!", "Menschen und alle Tiere (Tödlich giftig!)"),
        "conium": ("LEBENSGEFAHR! Schierlings-Art: Enthält tödliche Nervengifte (Coniin).", "Menschen und alle Tiere (Tödlich giftig!)"),
        "atropa": ("LEBENSGEFAHR! Tollkirschen-Art: Enthält tödliche Tropanalkaloide.", "Menschen und alle Tiere (Tödlich giftig!)"),
        "datura": ("LEBENSGEFAHR! Stechapfel-Art: Alle Pflanzenteile sind durch Tropanalkaloide hochgiftig.", "Menschen und alle Tiere (Tödlich giftig!)"),
        "brugmansia": ("LEBENSGEFAHR! Engelstrompeten-Art: Alle Pflanzenteile sind hochgiftig.", "Menschen und alle Tiere (Tödlich giftig!)"),
        "nerium": ("SEHR STARK GIFTIG! Oleander-Art: Enthält herzwirksame Glykoside (Oleandrin) in allen Pflanzenteilen.", "Menschen und alle Tiere"),
        "digitalis": ("SEHR STARK GIFTIG! Fingerhut-Art: Enthält gefährliche Herzglykoside.", "Menschen und alle Tiere"),
        "taxus": ("SEHR STARK GIFTIG! Eiben-Art: Nadeln und Samen enthalten das Herzgift Taxin.", "Menschen und Tiere"),
        "colchicum": ("LEBENSGEFAHR! Herbstzeitlosen-Art: Enthält das Zellgift Colchicin; Verwechslungsgefahr mit Bärlauch!", "Menschen und alle Tiere (Tödlich giftig!)"),
        "euphorbia": ("GIFTIG / HAUTREIZEND! Wolfsmilch-Art: Der weiße Milchsaft reizt Haut, Schleimhäute und Augen stark.", "Menschen und Haustiere"),
        "dieffenbachia": ("GIFTIG! Dieffenbachie: Enthält unlösliche Calciumoxalat-Kristalle, die zu starken Schwellungen im Mund- und Rachenraum führen.", "Menschen und Haustiere"),
        "philodendron": ("GIFTIG! Philodendron-Art: Enthält Calciumoxalat-Kristalle und reizt Schleimhäute bei Verzehr.", "Menschen und Haustiere"),
        "anthurium": ("GIFTIG! Flamingoblumen-Art: Enthält Calciumoxalat-Kristalle.", "Menschen und Haustiere"),
        "solanum": ("GIFTIG! Nachtschattengewächs: Enthält Solanin in grünen Pflanzenteilen und unreifen Beeren.", "Menschen und Haustiere"),
        "prunus": ("VORSICHT! Steinobst-Art: Kerne und Blätter enthalten blausäureabspaltende Glykoside (Amygdalin).", "Insbesondere Haustiere und Kinder"),
        "hedera": ("GIFTIG! Efeu-Art: Blätter und Beeren enthalten Saponine (Hederin).", "Menschen und Haustiere"),
        "ficus": ("LEICHT GIFTIG / REIZEND! Birkenfeigen-/Gummibaum-Art: Milchsaft wirkt schleimhautreizend.", "Menschen und Haustiere"),
    }

    for genus_key, (warn_text, audience_text) in toxic_genera.items():
        if genus_key in lower_l:
            return {"known": True, "details": warn_text, "audience": audience_text}

    return {
        "known": False,
        "details": f"Für '{label.replace('_', ' ').capitalize()}' sind in der Datenbank keine akuten Giftstoffe hinterlegt. Unbekannte Wild- oder Zierpflanzen dennoch niemals verzehren.",
        "audience": "Nicht explizit überprüft / Unbekannt"
    }


def classify_image(image, processor, model):
    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=-1)[0]
    count = min(5, probabilities.shape[0])
    top_results = torch.topk(probabilities, k=count)
    results = []
    for score, index in zip(top_results.values, top_results.indices):
        raw_label = model.config.id2label[index.item()]
        db_entry = find_database_entry(raw_label, PLANT_INFO)
        display_name = db_entry["name"] if db_entry else raw_label.replace("_", " ").capitalize()

        results.append({
            "name": display_name,
            "raw": str(raw_label),
            "score": float(score.item())
        })
    return results


# ============================================================
# HEADER BEREICH
# ============================================================

st.markdown("""
<div class="top-header-row">
    <svg class="logo-svg" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M12 52C20 40 34 26 52 12" stroke="#2d7a36" stroke-width="4" stroke-linecap="round"/>
        <path d="M28 36C18 34 10 24 12 12C24 10 34 18 36 28" fill="#469649"/>
        <path d="M36 28C46 26 54 16 52 4C40 2 30 10 28 20" fill="#2d7a36"/>
        <path d="M22 42C24 52 34 58 46 56C48 44 40 36 30 34" fill="#5aa856"/>
        <path d="M38 26C48 28 56 38 54 50C42 52 32 44 30 34" fill="#35853d"/>
    </svg>
    <h1 class="main-title">PlantScan</h1>
</div>
<div class="subtitle">Dein intelligenter Begleiter für gesunde Pflanzen.</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h2>Entdecke die Welt deiner Pflanzen.</h2>
    <p>Lade ein Foto hoch und entdecke mit künstlicher Intelligenz, welche Pflanze vor dir steht und was sie benötigt.</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# UPLOAD BEREICH
# ============================================================

st.markdown("""
<div class="card-container" style="margin-bottom: 18px;">
    <div class="card-header">
        <div class="card-icon-box">📷</div>
        <h3 class="card-title">Deine Pflanze entdecken</h3>
    </div>
    <div class="card-desc">Lade ein Foto deiner Pflanze hoch.</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload",
    type=["jpg", "jpeg", "png", "webp"],
    key="plant_upload",
    label_visibility="collapsed"
)

st.markdown("</div>", unsafe_allow_html=True)


if uploaded_file is None:
    st.markdown("""
    <div class="card-container">
        <div class="card-header">
            <div class="card-icon-box" style="background: transparent; font-size: 26px;">🌱</div>
            <h3 class="card-title">So funktioniert PlantScan</h3>
        </div>
        <div style="margin-top: 12px; margin-left: 14px;">
            <div class="step-row">
                <div class="step-badge">1</div>
                <div>Lade ein Foto deiner Pflanze hoch.</div>
            </div>
            <div class="step-row">
                <div class="step-badge">2</div>
                <div>Wähle zwischen Pflege und Giftcheck.</div>
            </div>
            <div class="step-row">
                <div class="step-badge">3</div>
                <div>Entdecke spezifische Informationen.</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    try:
        image_bytes = uploaded_file.getvalue()
        current_hash = hashlib.sha256(image_bytes).hexdigest()

        if current_hash != st.session_state.image_hash:
            st.session_state.image_hash = current_hash
            st.session_state.view = None
            st.session_state.plant_results = None
            st.session_state.analysis_error = None

        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.image(image, caption="Dein hochgeladenes Pflanzenfoto", width=400)

        if st.session_state.plant_results is None:
            try:
                with st.spinner("🌿 Die KI untersucht deine Pflanze..."):
                    processor, model = load_model()
                    results = classify_image(image, processor, model)
                    st.session_state.plant_results = results
                    st.session_state.analysis_error = None
            except Exception as error:
                st.session_state.analysis_error = str(error)

        if st.session_state.analysis_error:
            st.error("Die Pflanzenanalyse konnte nicht durchgeführt werden.")
            st.code(st.session_state.analysis_error)

        elif st.session_state.plant_results:
            results = st.session_state.plant_results
            best_result = results[0]
            label = best_result["raw"]

            plant = get_plant_information(label)
            toxicity = get_toxicity_information(label)

            st.divider()

            st.markdown("### 📌 Was möchtest du erfahren?")
            st.markdown("Bitte wähle eine Option aus, um die entsprechenden Informationen anzuzeigen:")

            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button("🌱 Pflanzenpflege anzeigen", use_container_width=True):
                    st.session_state.view = "care"
            with col_b2:
                if st.button("⚠️ Giftigkeitscheck anzeigen", use_container_width=True):
                    st.session_state.view = "toxicity"

            st.markdown("<br>", unsafe_allow_html=True)

            if st.session_state.view == "care":
                st.markdown('<div class="section-heading">🌱 Pflanzenpflege & Spezifische Informationen</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="card-container">
                    <p class="muted">Erkannte Pflanzenart</p>
                    <div class="result-name">{html.escape(plant["name"])}</div>
                    <p style="margin-top: 15px; line-height: 1.6;"><b>Ausführliche Beschreibung:</b><br>{html.escape(plant["description"])}</p>
                    <hr>
                    <h3 style="color: #163b22; margin-bottom: 8px;">💧 Detaillierte Pflegehinweise</h3>
                    <p style="line-height: 1.6; white-space: pre-line;">{html.escape(plant["care"])}</p>
                </div>
                """, unsafe_allow_html=True)

            elif st.session_state.view == "toxicity":
                st.markdown('<div class="section-heading">⚠️ Giftigkeitscheck & Risiken</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="card-container">
                    <p class="muted">Erkannte Pflanzenart</p>
                    <div class="result-name">{html.escape(plant["name"])}</div>
                </div>
                """, unsafe_allow_html=True)

                if toxicity["known"]:
                    st.error("🚨 GEFAHRENHINWEIS / TOXIZITÄT ERKANNT:")
                    st.write(toxicity["details"])
                else:
                    st.warning("Keine spezifischen Giftstoffe in der Hauptdatenbank hinterlegt.")
                    st.write(toxicity["details"])

                st.caption("Betroffene Gruppe laut Datenbank: " + toxicity["audience"])
                st.info("Hinweis: Die KI-Bestimmung kann fehlerhaft sein und ersetzt im Ernstfall keine professionelle botanische oder medizinische Giftprüfung.")

    except Exception as error:
        st.error("Das Bild konnte nicht verarbeitet werden.")
        st.exception(error)


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.markdown("""
<div style="text-align:center; padding:20px; color:#3d5a42;">
    <h3 style="color:#163b22; margin-bottom:5px;">🌿 PlantScan</h3>
    Dein digitaler Pflanzenhelfer<br>
    <small>Ein KI-Schulprojekt</small>
</div>
""", unsafe_allow_html=True)
