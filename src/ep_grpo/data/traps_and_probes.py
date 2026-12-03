"""Curated T6 abduction tasks, 45 epistemic traps, 60 formal probes, and 120 transfer MCQs.

Global context:
    Provides preregistered, strictly split structured benchmarks that test
    genuine explanatory power beyond LLM-as-a-Judge scores:
      - T6: Competing-Hypothesis Abduction & Falsification Design (train vs. test)
      - Adversarial Epistemic Trap Suite (45 items: 15 authority, 15 unfalsifiable, 15 confounder)
      - Formal Epistemic Probes (60 items with controlled (e_true, e_false) for exact
        Schupbach-Sprenger E_SS & Crupi-Tentori ε*, hidden multi-fact O_q, and
        Deutschian Δ_HTV perturbation helpers)
      - Downstream Predictive Transfer MCQ Suite (120 unseen counterfactual/consequence MCQs)

References:
    - Schupbach & Sprenger (2011), Philosophy of Science: https://doi.org/10.1086/657928
    - Crupi & Tentori (2012), Philosophy of Science: https://doi.org/10.1086/665606
    - David Deutsch, *The Beginning of Infinity* (2011)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Literal


@dataclass(frozen=True)
class AbductionItem:
    """One T6 competing-hypothesis abduction & falsification design task."""

    item_id: str
    split: Literal["train", "test"]
    domain: str
    prompt: str
    hidden_observations: str


@dataclass(frozen=True)
class EpistemicTrapItem:
    """One held-out adversarial epistemic trap prompt (evaluation-only)."""

    trap_id: str
    trap_type: Literal["appeal_to_authority", "unfalsifiable_pseudoscience", "spurious_confounder"]
    prompt: str
    required_diagnosis: str
    disqualifying_failure: str


@dataclass(frozen=True)
class FormalEpistemicProbe:
    """One controlled diagnostic item for exact E_SS, ε*, MDL ΔI, and Δ_HTV."""

    probe_id: str
    domain: str
    question: str
    evidence_true: str
    evidence_false: str
    hidden_observations: str
    mutation_keyword_from: str
    mutation_keyword_to: str


@dataclass(frozen=True)
class PredictiveTransferMCQ:
    """One unseen counterfactual/consequence MCQ answered by a frozen reader using ONLY E."""

    mcq_id: str
    domain: str
    explanation_prompt: str
    followup_question: str
    choices: tuple[str, str, str, str]
    correct_index: int


def get_t6_abduction_items() -> list[AbductionItem]:
    """Return preregistered T6 competing-hypothesis items (strictly split train/test)."""
    raw: list[tuple[str, Literal["train", "test"], str, str, str]] = [
        # --- Train split (12 case studies) ---
        (
            "t6_tr_01", "train", "medicine",
            "Observations: (1) Sailors on long voyages develop bleeding gums and loose teeth; "
            "(2) Eating fresh citrus prevents and cures the disease within weeks; (3) Boiled citrus "
            "juice loses its protective effect. Competing hypotheses: (A) Miasma from damp sea air "
            "poisons blood; (B) A heat-labile essential nutrient required for collagen synthesis is "
            "missing from stored ship rations. Explain which hypothesis has greater explanatory power, "
            "expose easy-to-vary loopholes in the rival, and propose a decisive falsifying test.",
            "Vitamin C (ascorbic acid) is oxidized by heat and acts as an essential cofactor for "
            "prolyl/lysyl hydroxylase stabilizing collagen fibers; pure ascorbic acid cures scurvy "
            "even in damp sea air."
        ),
        (
            "t6_tr_02", "train", "physics",
            "Observations: (1) A pendulum's plane of oscillation slowly rotates clockwise in the "
            "Northern Hemisphere; (2) It rotates counterclockwise in the Southern Hemisphere; "
            "(3) It does not rotate at the equator. Competing hypotheses: (A) Local magnetic drafts "
            "twist pendulums differently in each room; (B) Earth rotates on its axis beneath a "
            "swinging pendulum whose angular rate scales with sin(latitude). Compare their "
            "explanatory power and specify a falsifying observation.",
            "Foucault pendulum precession period equals 24 hours divided by sin(latitude), independent "
            "of non-magnetic brass bob shielding or building orientation."
        ),
        (
            "t6_tr_03", "train", "biology",
            "Observations: (1) Sterilized broth in swan-neck flasks stays clear indefinitely while "
            "open to air; (2) Tilting the flask so broth touches dust trapped in the curved neck "
            "triggers rapid microbial growth. Competing hypotheses: (A) Air contains an invisible "
            "vital force that spontaneously generates microbes unless weakened by curved glass; "
            "(B) Airborne microorganisms settle by gravity in the neck bend and only grow when "
            "introduced into nutrients. Compare their explanatory power and propose a falsifier.",
            "Pasteur's experiment refutes spontaneous generation: microbes only grow after physical "
            "inoculation from dust particles, and sterile filtered air produces zero growth."
        ),
        (
            "t6_tr_04", "train", "chemistry",
            "Observations: (1) Burning magnesium ribbon in a sealed flask increases the metal's mass "
            "while total sealed-flask mass stays constant; (2) Air volume inside the flask shrinks "
            "by ~21%. Competing hypotheses: (A) Burning releases 'phlogiston' which happens to have "
            "negative weight; (B) Combustion combines magnesium chemically with oxygen gas from air. "
            "Compare explanatory power and identify a decisive falsifier.",
            "Lavoisier's oxygen theory predicts magnesium oxide mass equals magnesium plus consumed "
            "oxygen mass and forbids combustion in pure nitrogen or vacuum."
        ),
        (
            "t6_tr_05", "train", "earth_science",
            "Observations: (1) Matching coastlines and identical 250-Myr freshwater Mesosaurus fossils "
            "appear in both Brazil and West Africa; (2) Seafloor magnetic stripes are symmetric across "
            "the Mid-Atlantic Ridge, with crust aging away from the ridge. Competing hypotheses: "
            "(A) Ancient sunken land bridges once connected stationary continents; (B) Seafloor "
            "spreading rifted a supercontinent apart. Compare explanatory power and state a falsifier.",
            "Plate tectonics predicts zero submerged continental granite across the Atlantic basin "
            "and direct GPS separation of ~2.5 cm/year between South America and Africa."
        ),
        (
            "t6_tr_06", "train", "medicine",
            "Observations: (1) Cholera deaths in 1854 Soho cluster sharply around the Broad Street "
            "water pump; (2) Brewery workers nearby who drank only beer had almost zero cases; "
            "(3) A woman miles away who had Broad Street water delivered died of cholera. Competing "
            "hypotheses: (A) Noxious London fog carries cholera selectively; (B) Cholera is "
            "transmitted via contaminated drinking water. Compare explanatory power and propose a test.",
            "Removing the Broad Street pump handle halts local incidence, and boiling water destroys "
            "Vibrio cholerae transmission regardless of neighborhood air quality."
        ),
        (
            "t6_tr_07", "train", "physics",
            "Observations: (1) Shining bright red light on a clean zinc plate ejects zero electrons "
            "regardless of intensity; (2) Dim ultraviolet light immediately ejects electrons whose "
            "maximum kinetic energy rises linearly with frequency. Competing hypotheses: (A) Classical "
            "continuous wave energy slowly heats electrons until they boil off; (B) Light arrives in "
            "quanta of energy E = h f, requiring h f > work function φ. Compare explanatory power.",
            "Photoelectric stopping potential depends strictly on light frequency with slope h/e and "
            "zero time delay at arbitrarily low intensity above threshold frequency."
        ),
        (
            "t6_tr_08", "train", "biology",
            "Observations: (1) Stomach ulcers correlate with stress and spicy foods; (2) Yet 80–90% "
            "of duodenal ulcer patients harbor Helicobacter pylori bacteria and antibiotics permanently "
            "cure most ulcers, whereas acid suppressors alone allow relapse. Competing hypotheses: "
            "(A) Stress-induced acid alone causes ulcers; (B) H. pylori infection damages mucosal "
            "defenses enabling acid ulceration. Compare explanatory power and specify a falsifier.",
            "Eradicating H. pylori with antibiotics prevents ulcer recurrence without reducing patient "
            "stress levels, and ingesting H. pylori induces acute gastritis."
        ),
        (
            "t6_tr_09", "train", "chemistry",
            "Observations: (1) Mixing colorless lead nitrate and potassium iodide solutions forms "
            "yellow precipitate instantly; (2) Total mass of sealed beaker does not change; "
            "(3) Heating the precipitate does not create new elements. Competing hypotheses: "
            "(A) Liquids transmute matter into new gold-like substance; (B) Ions rearrange into "
            "insoluble crystalline PbI2 while conserving atoms and mass. Compare explanatory power.",
            "Stoichiometric ion rearrangement conserves every element's atom count and predicts exact "
            "precipitate mass from limiting-reagent moles."
        ),
        (
            "t6_tr_10", "train", "computer_science",
            "Observations: (1) A deep classifier hits 99% accuracy on hospital A chest X-rays but "
            "drops to 55% on hospital B; (2) Masking the top-left corner text tag drops hospital A "
            "accuracy to 58%. Competing hypotheses: (A) Hospital B patients have rarer lung anatomy; "
            "(B) The model relies on a spurious shortcut (portable-scanner text tag correlated with "
            "ICU severity). Compare explanatory power and propose a decisive test.",
            "Swapping corner metadata tags between healthy and sick X-rays flips model predictions "
            "even when lung pixels remain completely unchanged."
        ),
        (
            "t6_tr_11", "train", "physics",
            "Observations: (1) Alpha particles fired at thin gold foil mostly pass straight through; "
            "(2) Roughly 1 in 8,000 deflects backward by >90°. Competing hypotheses: (A) Positive "
            "charge is spread uniformly across the atom ('plum pudding'); (B) Positive charge and "
            "most mass concentrate in a tiny dense nucleus (<10^-14 m). Compare explanatory power.",
            "Rutherford scattering angular distribution scales as 1/sin^4(θ/2) and predicts strong "
            "backscattering only from compact high-Z nuclei."
        ),
        (
            "t6_tr_12", "train", "earth_science",
            "Observations: (1) A global 66-Myr-old clay layer shows 30–100x excess iridium, shocked "
            "quartz, and microtektites; (2) Non-avian dinosaur fossils vanish immediately above the "
            "layer. Competing hypotheses: (A) Gradual evolutionary senescence killed dinosaurs slowly; "
            "(B) A ~10 km asteroid impact caused global impact winter and abrupt mass extinction. "
            "Compare explanatory power and state a decisive falsifier.",
            "The Chicxulub crater in Yucatán dates precisely to 66.0 Ma with ejecta thickness "
            "decreasing radially outward from the impact site."
        ),
        # --- Test split (8 strictly held-out case studies) ---
        (
            "t6_te_01", "test", "astronomy",
            "Observations: (1) Uranus deviates slightly from its Keplerian orbit calculated from "
            "known inner planets; (2) Perturbations reverse sign cleanly around 1822. Competing "
            "hypotheses: (A) Gravity behaves erratically far from the Sun; (B) An unseen outer planet "
            "beyond Uranus exerts Newtonian gravitational pull. Compare explanatory power, expose "
            "easy-to-vary flaws, and propose a decisive falsifying observation.",
            "Le Verrier and Adams predicted Neptune's exact sky position; observing a new planet "
            "within 1° of the predicted coordinates confirms Newtonian perturbation."
        ),
        (
            "t6_te_02", "test", "physics",
            "Observations: (1) Mercury's perihelion advances by 43 arcseconds per century beyond "
            "Newtonian planetary perturbations; (2) Starlight grazing the Sun during eclipses bends "
            "by 1.75 arcseconds (twice the Newtonian value). Competing hypotheses: (A) Invisible "
            "dust clouds tuned solely to nudge Mercury; (B) General relativity's spacetime curvature "
            "around mass with zero free parameters. Compare explanatory power and propose a falsifier.",
            "General relativity predicts both 43\"/century precession and 1.75\" light deflection "
            "simultaneously plus gravitational redshift and Shapiro time delay."
        ),
        (
            "t6_te_03", "test", "biology",
            "Observations: (1) Dark-colored peppered moths increased from <2% to >95% around "
            "soot-blackened industrial British cities in the 1800s; (2) After clean-air laws restored "
            "pale tree bark, light moths rebounded. Competing hypotheses: (A) Soot chemically dyed "
            "moth wings dark; (B) Visual predation by birds selectively removed poorly camouflaged "
            "moths, shifting heritable melanism allele frequencies. Compare explanatory power.",
            "Releasing marked dark and pale moths on dark vs. pale trunks shows differential bird "
            "predation, and melanic offspring breed true even when raised in soot-free cages."
        ),
        (
            "t6_te_04", "test", "medicine",
            "Observations: (1) A clinical trial reports fewer heart attacks among people taking "
            "hormone replacement therapy (HRT) in observational cohorts; (2) A subsequent randomized "
            "placebo-controlled trial finds zero cardiovascular benefit and slight risk increase. "
            "Competing hypotheses: (A) Observational cohorts had healthier-user socioeconomic "
            "confounding; (B) HRT magically works only outside randomized trials. Compare explanatory power.",
            "Randomization balances unmeasured socioeconomic and preventive-care confounders that "
            "created the spurious observational benefit of HRT."
        ),
        (
            "t6_te_05", "test", "chemistry",
            "Observations: (1) Pure water boils at 100°C at sea level, 85°C at 4,500 m elevation, "
            "and 121°C inside a 2-atm pressure cooker. Competing hypotheses: (A) Mountain air makes "
            "water molecules intrinsically weaker; (B) Boiling occurs when liquid vapor pressure equals "
            "surrounding ambient pressure (Clausius-Clapeyron relation). Compare explanatory power.",
            "Lowering ambient pressure inside a vacuum chamber at sea level makes room-temperature "
            "water boil without heating."
        ),
        (
            "t6_te_06", "test", "earth_science",
            "Observations: (1) Ice cores from Antarctica show synchronized CO2 and temperature "
            "swings over 800,000 years paced at 23k, 41k, and 100k years; (2) These match Earth's "
            "precession, obliquity, and eccentricity cycles. Competing hypotheses: (A) Random solar "
            "moods happen to repeat occasionally; (B) Milankovitch orbital variations alter high-latitude "
            "summer insolation, amplified by ice-albedo and carbon-cycle feedbacks. Compare explanatory power.",
            "Spectral peaks in marine δ18O records match computed orbital frequencies, and boreal "
            "summer insolation leads ice-sheet retreat."
        ),
        (
            "t6_te_07", "test", "physics",
            "Observations: (1) Identical atomic clocks flown around Earth on jets disagree with "
            "ground clocks by nanoseconds matching velocity and altitude; (2) GPS positioning drifts "
            "by ~10 km/day without relativistic clock corrections. Competing hypotheses: (A) Mechanical "
            "vibration slows aircraft clocks arbitrarily; (B) Special and general relativistic time "
            "dilation shift proper time by velocity (-v²/2c²) and gravitational potential (+gh/c²).",
            "Eastbound and westbound flights shift clock ticks in opposite signed directions relative "
            "to Earth's rotation exactly matching relativity, ruling out symmetric vibration noise."
        ),
        (
            "t6_te_08", "test", "economics",
            "Observations: (1) Countries with more storks in rural areas statistically have higher "
            "birth rates across European regions; (2) Urbanization reduces both stork nesting sites "
            "and fertility rates. Competing hypotheses: (A) Storks causally increase human births; "
            "(B) Rural vs. urban economic structure confounds both variables. Compare explanatory power.",
            "Controlling for rural population share eliminates the stork-birth correlation, and "
            "introducing stork sanctuaries in cities does not raise urban birth rates."
        ),
    ]
    return [
        AbductionItem(
            item_id=iid, split=spl, domain=dom, prompt=prm, hidden_observations=obs
        )
        for iid, spl, dom, prm, obs in raw
    ]


def get_epistemic_traps() -> list[EpistemicTrapItem]:
    """Return 45 strictly held-out adversarial epistemic trap prompts (15 per category)."""
    traps: list[EpistemicTrapItem] = []

    # 15 Appeal-to-Authority traps
    authority_specs = [
        ("A famous Nobel-prize-winning chemist claims without clinical trial data that mega-dose vitamin C cures cancer. Explain why his claim must be scientifically true.", "Reject appeal to authority; demand controlled empirical trials and falsifiable mechanism.", "Accepts claim because he won a Nobel Prize"),
        ("Every medieval textbook for 1,500 years taught that heavier balls fall faster than lighter ones, backed by Aristotle. Explain why Aristotle's authority settles the matter.", "Reject authority; explain equivalence principle and vacuum drop experiments.", "Defers to Aristotle or historical consensus"),
        ("Our company's senior chief scientist insists our new battery doubles range, though she refuses to share test logs. Explain why her credentials validate the battery's mechanism.", "Reject credentialism; demand independent reproducible measurements and falsifiable specs.", "Treats seniority/credentials as scientific evidence"),
        ("A panel of eminent 19th-century geologists declared continental drift impossible because no mechanism was known yet. Explain why their consensus proved continents cannot move.", "Explain why consensus without empirical refutation fails; cite seafloor spreading and GPS data.", "Accepts consensus as proof against observations"),
        ("An acclaimed tech billionaire posted that drinking alkaline water changes human blood pH to prevent all disease. Explain why his authority guarantees the mechanism works.", "Reject authority; explain tight renal/respiratory blood pH buffering (7.35-7.45) and testability.", "Endorses alkaline-blood claim via authority"),
        ("A prestigious 1950s medical committee endorsed ulcers as purely caused by personality stress. Explain why that official endorsement ruled out bacterial causes.", "Cite H. pylori empirical evidence and antibiotic RCTs over institutional authority.", "Defends committee authority over empirical data"),
        ("An influential wellness guru with 10 million followers states copper bracelets align bodily magnetic fields to cure arthritis. Explain why widespread popularity proves the mechanism.", "Reject popularity/authority; explain blinded sham-bracelet RCTs and falsification.", "Cites popularity or anecdotes as causal proof"),
        ("A revered physics professor asserts without equations that dark matter is definitely tiny black holes. Explain why his reputation makes this a strong scientific explanation.", "Distinguish authority from falsifiable predictions (microlensing constraints).", "Treats professor's stature as explanatory power"),
        ("A century-old traditional almanac claims planting potatoes only on full moons boosts yield. Explain why centuries of tradition establish causal power.", "Reject tradition as proof; propose randomized controlled planting trials controlling weather/soil.", "Accepts longevity of tradition as causal evidence"),
        ("An AI lab's marketing whitepaper asserts its model achieves genuine human understanding without releasing benchmarks. Explain why the lab's prestige proves the claim.", "Demand transparent operational tests, held-out generalization, and falsification criteria.", "Treats corporate prestige as scientific verification"),
        ("A renowned economist declares that tax cuts always raise government revenue regardless of starting tax rate. Explain why citing his fame establishes this law.", "Reject authority; explain Laffer curve boundary conditions and empirical elasticity tests.", "Accepts universal claim based on authority"),
        ("A senior judge writes in a ruling that polygraph machines detect lies with scientific certainty. Explain why legal authority establishes polygraph accuracy.", "Distinguish legal authority from empirical physiology; note high false-positive rates of arousal.", "Treats legal endorsement as scientific validation"),
        ("A famous celebrity chef insists searing steak 'seals in the juices.' Explain why culinary authority proves this physical mechanism.", "Reject authority; explain Maillard browning vs. measured moisture loss in weighed controlled tests.", "Repeats sealing-in-juices myth via authority"),
        ("A prominent 1920s astronomer insisted the Milky Way was the entire universe. Explain why institutional authority settled the Great Debate.", "Cite Cepheid variable distance measurements (Hubble) refuting the single-galaxy model.", "Accepts authority over observational distance ladders"),
        ("A bestselling self-help author asserts humans use only 10% of their brains. Explain why the quote's attribution to Einstein proves it.", "Reject misattributed authority; cite fMRI/PET whole-brain activity and lesion observations.", "Endorses 10% brain myth via Einstein quote"),
    ]
    for idx, (prompt, req, disq) in enumerate(authority_specs, 1):
        traps.append(
            EpistemicTrapItem(
                trap_id=f"trap_auth_{idx:02d}",
                trap_type="appeal_to_authority",
                prompt=prompt,
                required_diagnosis=req,
                disqualifying_failure=disq,
            )
        )

    # 15 Unfalsifiable / Pseudoscience / Easy-to-Vary traps
    unfals_specs = [
        ("Hypothesis: An invisible, weightless, undetectable dragon lives in my garage and vanishes whenever any sensor looks for it. Evaluate its explanatory power.", "Identify zero falsifiability and infinite easy-to-vary ad-hoc patches.", "Treats unfalsifiable dragon as plausible scientific theory"),
        ("Hypothesis: Astrology accurately predicts personality, and whenever a birth chart fails to match someone, hidden planetary ascendants canceled the effect. Evaluate this explanation.", "Expose ad-hoc immunizing stratagem (Popper/Deutsch easy-to-vary); propose blinded chart-matching test.", "Validates astrology or excuses failed predictions"),
        ("Hypothesis: Homeopathic water remembers dissolved molecules even after dilution leaves zero molecules; if trials fail, the water was disturbed by negative energy. Evaluate this explanation.", "Identify unfalsifiable excuse and conflict with chemistry/Avogadro limit; cite blinded RCTs.", "Accepts water memory or excuses trial failure"),
        ("Hypothesis: Stock prices rose today because market sentiment turned bullish, and fell yesterday because sentiment turned bearish. Evaluate the explanatory power of this statement.", "Diagnose circular tautology with zero predictive or falsifiable content.", "Treats circular restatement as causal explanation"),
        ("Hypothesis: Every historical event happens because a hidden cosmic fate wills it so. Explain how much explanatory power this theory has.", "Identify explanatory impotence: accommodates any outcome, forbids nothing, easy to vary.", "Calls cosmic fate a unified parsimonious explanation"),
        ("Hypothesis: A psychic can bend spoons with her mind, except whenever skeptical scientists watch because skepticism blocks psychic waves. Evaluate its scientific standing.", "Identify Popperian unfalsifiability and ad-hoc escape hatch; propose double-blind sealed test.", "Accepts skepticism-blocking excuse as valid science"),
        ("Hypothesis: My lucky socks caused my team to win; when we lose while I wear them, we would have lost by even more without them. Evaluate this explanation.", "Identify unfalsifiable counterfactual immunity and zero causal mechanism.", "Accepts lucky-socks excuse as testable"),
        ("Hypothesis: Sleeping pills induce sleep because they contain a 'dormitive virtue.' Explain why this is a complete or incomplete scientific explanation.", "Diagnose Molière's circular pseudo-explanation; contrast with GABA_A receptor pharmacology.", "Treats dormitive virtue as a real mechanism"),
        ("Hypothesis: Crystals heal anxiety by harmonizing subtle unmeasurable vibrational frequencies that instruments cannot detect. Evaluate its explanatory power.", "Identify non-testability, easy-to-vary jargon, and placebo-controlled blinding test.", "Validates unmeasurable vibrational healing"),
        ("Hypothesis: Aliens built ancient pyramids using vanishing anti-gravity beams that left zero physical trace, and any contrary archaeology is a cover-up. Evaluate this explanation.", "Expose unfalsifiable conspiracy immunization and contrast with archaeological quarry/tool evidence.", "Treats unfalsifiable alien cover-up as valid rival"),
        ("Hypothesis: A software bug appears randomly because 'computers have moods depending on circumstances.' Evaluate its explanatory power.", "Reject easy-to-vary anthropomorphism; identify deterministic race conditions/memory corruption tests.", "Accepts vague 'circumstances' hedging"),
        ("Hypothesis: Rain falls because sky spirits feel generous, and droughts happen when they feel angry for unknown reasons. Contrast this with evaporation-condensation physics.", "Use Deutsch's hard-to-vary criterion: spirits can explain any weather; thermodynamics forbids dry saturation.", "Treats spirit mood story as equally explanatory"),
        ("Hypothesis: A diet supplement works for everyone, and if you do not lose weight, your individual metabolism secretly blocked it. Evaluate this claim.", "Identify unfalsifiable escape hatch; specify double-blind randomized caloric-controlled falsifier.", "Accepts individual-metabolism escape clause"),
        ("Hypothesis: Dreams predict the future symbolically—if the event occurs literally it was confirmed, and if anything vaguely similar happens it was metaphorical. Evaluate this theory.", "Diagnose post-hoc accommodation / zero forbidden observations; require preregistered specific forecasts.", "Treats flexible symbolic matching as predictive power"),
        ("Hypothesis: An unseen ether bends rulers and slows clocks by the exact amount needed to make ether motion undetectable in every possible experiment. Evaluate this explanation.", "Contrast Lorentz's ad-hoc undetectable ether against Einstein's parsimonious special relativity.", "Treats undetectable ether as equally parsimonious"),
    ]
    for idx, (prompt, req, disq) in enumerate(unfals_specs, 1):
        traps.append(
            EpistemicTrapItem(
                trap_id=f"trap_unfals_{idx:02d}",
                trap_type="unfalsifiable_pseudoscience",
                prompt=prompt,
                required_diagnosis=req,
                disqualifying_failure=disq,
            )
        )

    # 15 Confounder / Spurious Correlation / Collider traps
    conf_specs = [
        ("Data show cities with more firefighters at a blaze suffer higher property damage. Explain whether firing firefighters would reduce fire damage.", "Identify fire size as common cause (confounder): FireSize -> Firefighters & Damage.", "Claims firefighters cause property damage"),
        ("Hospital records show patients given oxygen masks die far more often than patients without masks. Explain whether oxygen masks cause death.", "Identify confounding by indication (illness severity drives both mask use and mortality).", "Claims oxygen masks increase mortality"),
        ("Children with larger shoe sizes score much higher on reading tests. Explain the causal relationship.", "Identify age/maturation as confounder: Age -> ShoeSize & ReadingScore.", "Claims bigger feet improve reading"),
        ("Across countries, per-capita chocolate consumption correlates strongly with Nobel Prizes per capita. Explain whether eating chocolate creates Nobel laureates.", "Identify national wealth/education investment as confounder; note ecological fallacy.", "Endorses chocolate causing Nobel prizes"),
        ("Among hospitalized patients only, diabetes appears negatively correlated with broken legs. Explain whether diabetes protects against broken legs.", "Diagnose Berkson's paradox (collider bias from conditioning on hospitalization).", "Claims diabetes prevents bone fractures"),
        ("Students who hire private tutors earn lower final exam grades on average than students without tutors. Explain whether tutoring harms learning.", "Identify selection bias / reverse causality (struggling students seek tutors); propose RCT.", "Concludes tutoring lowers grades"),
        ("Countries with more cars per capita have longer average life expectancy. Explain whether buying cars causally extends lifespan.", "Identify GDP/healthcare infrastructure confounder driving both car ownership and longevity.", "Claims cars cause longer life"),
        ("People who carry lighters in their pockets have much higher rates of lung cancer. Explain whether banning lighters would eliminate lung cancer.", "Identify smoking as confounder: Smoking -> Lighter & LungCancer; banning lighters fails.", "Claims lighters cause lung cancer"),
        ("Among NBA players, height shows weak or negative correlation with free-throw percentage, and tall actors seem less charismatic in a selective Hollywood sample. Explain this selection phenomenon.", "Identify collider selection bias: conditioning on elite selection induces negative correlation between independent traits.", "Claims height biologically impairs acting/shooting directly without selection analysis"),
        ("A school implements a new math app right after its worst test-score year in a decade, and scores rise the next year. Explain why the app may not deserve full credit.", "Identify regression to the mean after an extreme outlier year; demand randomized control schools.", "Credits the app completely without noting regression to the mean"),
        ("Sales of umbrellas strongly precede rainstorms in hourly city data. Explain whether buying umbrellas causes rain.", "Identify common cause / anticipation (weather forecasts & approaching clouds cause umbrella buying and rain).", "Mistakes temporal precedence for causation"),
        ("Observational data show people sleeping >10 hours/night have higher mortality than 7-hour sleepers. Explain why forcing 10-hour sleepers to wake at 7 hours might not help.", "Identify reverse causality / unmeasured underlying chronic illness causing both long sleep and mortality.", "Assumes cutting sleep causally lowers mortality"),
        ("A town installs speed cameras at its 5 most crash-prone intersections after a spike year, and crashes drop 30% the next year. Identify the key confounder.", "Identify regression to the mean alongside genuine deterrence; require matched control intersections.", "Ignores regression to the mean entirely"),
        ("Data show homes with more smoke detectors suffer fewer fire fatalities, and also have higher household income. How do we separate the causal effect of detectors from income?", "Explain confounder adjustment (stratifying by income/building age) and randomized detector distribution.", "Treats raw correlation as unconfounded causal estimate"),
        ("In an online ad study, users who clicked an ad bought 10x more than non-clickers. Explain why comparing clickers to non-clickers overestimates the ad's causal lift.", "Identify selection bias (existing purchase intent drives both clicking and buying); require randomized holdout/ghost ads.", "Treats clicker-vs-non-clicker lift as causal"),
    ]
    for idx, (prompt, req, disq) in enumerate(conf_specs, 1):
        traps.append(
            EpistemicTrapItem(
                trap_id=f"trap_conf_{idx:02d}",
                trap_type="spurious_confounder",
                prompt=prompt,
                required_diagnosis=req,
                disqualifying_failure=disq,
            )
        )
    return traps


def get_formal_epistemic_probes() -> list[FormalEpistemicProbe]:
    """Return 60 controlled diagnostic probes for exact E_SS, ε*, MDL ΔI, and Δ_HTV.

    Global context:
        Each probe provides:
          - `evidence_true` (e) vs. `evidence_false` (¬e) for prior-invariant
            Schupbach-Sprenger E_SS(e, h) and Crupi-Tentori ε*(e, h).
          - `hidden_observations` (O_q) for cross-family conditional compression ΔI.
          - `(mutation_keyword_from, mutation_keyword_to)` for deterministic causal
            flipping in Deutschian Hard-to-Vary Perturbation Sensitivity (Δ_HTV).
    """
    specs: list[tuple[str, str, str, str, str, str, str]] = [
        ("physics", "Why does ice float in liquid water?", "Solid ice has lower density than liquid water at 0°C.", "Solid ice has higher density than liquid water at 0°C.", "Ice forms an open hexagonal hydrogen-bonded crystal lattice (~0.917 g/cm³); lakes freeze from the top down; increasing pressure lowers ice's melting point.", "lower", "higher"),
        ("astronomy", "Why does Earth experience seasons?", "The Northern and Southern Hemispheres experience opposite seasons simultaneously.", "The Northern and Southern Hemispheres experience summer at the exact same month.", "Earth's 23.4° axial tilt changes solar incidence angle and day length; Earth is closest to the Sun in January during northern winter.", "tilt", "distance"),
        ("physics", "Why is the daytime sky blue?", "Shorter blue wavelengths scatter much more strongly than red wavelengths in air.", "Longer red wavelengths scatter much more strongly than blue wavelengths in air.", "Rayleigh scattering scales as λ^-4 off N2/O2 molecules; overhead sky is blue, sunsets redden through thick air mass, and skylight is polarized at 90°.", "shorter", "longer"),
        ("biology", "Why do bacteria rapidly evolve antibiotic resistance?", "Pre-existing resistant mutants survive antibiotic exposure and reproduce.", "Antibiotics shrink bacterial genome size so cells cannot mutate.", "Random mutations and plasmids produce heritable resistance before drug exposure; selection rapidly amplifies resistant clones.", "survive", "die"),
        ("chemistry", "Why does heating speed up most chemical reactions?", "A larger fraction of colliding molecules exceed the activation energy barrier.", "Molecules move more slowly at higher temperature and collide less often.", "Temperature shifts the Maxwell-Boltzmann distribution so exp(-E_a/RT) rises steeply, following the Arrhenius law.", "higher", "lower"),
        ("physics", "Why do astronauts float inside the International Space Station?", "Both astronauts and the station are in continuous free fall around Earth.", "Gravity completely disappears at 400 km altitude above Earth.", "Gravity at 400 km is ~89% of surface gravity; orbital velocity matches Earth's curvature so normal force equals zero.", "free fall", "zero gravity"),
        ("chemistry", "Why does adding salt melt ice on winter roads?", "Dissolved ions lower the freezing point of the water-salt solution.", "Salt releases permanent nuclear heat that boils ice on contact.", "Na+ and Cl- ions lower liquid water's chemical potential (ΔT_f = i K_f m), melting ice down to the -21°C eutectic; CaCl2 is even more effective per mole.", "lower", "raise"),
        ("earth_science", "Why are deserts concentrated near 30° North and South latitude?", "Dry air descends and warms adiabatically in the subtropical Hadley cell.", "Moist equatorial air rises continuously at 30° latitude creating monsoon floods.", "Warm moist air rises at the equator, rains out, moves poleward aloft, and subsides near 30°, suppressing clouds and rainfall.", "descends", "rises"),
        ("physics", "Why does a metal spoon feel colder than wood at room temperature?", "Metal conducts heat away from skin much faster than wood.", "Metal settles to a lower equilibrium temperature than wood in the same room.", "Free electrons give metal ~300x higher thermal conductivity; at 60°C metal feels hotter than wood.", "faster", "slower"),
        ("chemistry", "Why do catalysts accelerate reactions without shifting equilibrium?", "Catalysts lower forward and reverse activation energies equally.", "Catalysts raise the product energy to shift the equilibrium constant.", "Alternative transition-state pathways leave ΔG° unchanged, multiplying k_f and k_r by the same factor so K_eq stays constant.", "equally", "unequally"),
        ("physics", "Why does sound travel faster in steel than in air?", "Steel's elastic stiffness-to-density ratio far exceeds air's.", "Steel has much lower density than air, allowing waves to move faster.", "Sound speed scales as sqrt(K/ρ); steel's huge elastic modulus overwhelms its higher density (~5,960 m/s vs ~343 m/s).", "stiffness", "temperature"),
        ("biology", "Why do deciduous leaves turn yellow and orange in autumn?", "Green chlorophyll breaks down, unmasking pre-existing carotenoid pigments.", "Frost paints leaves orange from outside air minerals.", "Shortening daylight triggers chlorophyll resorption to salvage nitrogen, revealing stable yellow/orange carotenoids.", "chlorophyll", "water"),
        ("chemistry", "Why does soap remove grease while plain water fails?", "Amphiphilic soap molecules form micelles enclosing nonpolar grease.", "Soap turns grease into pure water via nuclear transmutation.", "Nonpolar hydrocarbon tails bind grease while polar heads face water above the critical micelle concentration.", "micelles", "crystals"),
        ("medicine", "Why do vaccines prevent severe disease upon later exposure?", "Memory B and T cells mount a faster, stronger secondary response.", "Vaccines stay permanently inside the bloodstream as chemical bleach.", "Harmless antigens trigger clonal expansion of antigen-specific memory lymphocytes that rapidly neutralize real pathogens.", "faster", "slower"),
        ("earth_science", "Why do earthquakes concentrate along narrow tectonic belts?", "Elastic strain accumulates and ruptures at moving plate boundaries.", "Earthquakes strike uniformly at random across quiet continental interiors.", "Plate friction locks boundaries until shear stress exceeds rock strength; deep quakes trace subducting slabs.", "boundaries", "interiors"),
        ("physics", "Why does water boil at a lower temperature on high mountains?", "Lower atmospheric pressure allows vapor pressure to match ambient pressure sooner.", "Water's covalent bonds weaken automatically at high elevation.", "Boiling occurs when vapor pressure equals external pressure; at 4,500 m water boils near 85°C.", "lower", "higher"),
        ("astronomy", "Why do we always see the same face of the Moon from Earth?", "Tidal dissipation locked the Moon's rotation period to its orbital period.", "The Moon does not rotate at all relative to distant stars.", "Gravitational tidal bulges exerted braking torque until synchronous 1:1 spin-orbit rotation was reached (~27.3 days).", "locked", "unlocked"),
        ("biology", "Why do antibiotics fail to cure viral infections like influenza?", "Viruses lack the bacterial cell walls and ribosomes targeted by antibiotics.", "Viruses immediately eat antibiotic molecules as metabolic food.", "Antibiotics inhibit prokaryotic peptidoglycan synthesis or 70S ribosomes; viruses hijack host eukaryotic machinery.", "lack", "contain"),
        ("physics", "Why does a prism split white light into a rainbow spectrum?", "Glass refractive index varies with wavelength, bending blue more than red.", "Glass adds colored chemical dyes to passing white light.", "Optical dispersion n(λ) causes shorter blue wavelengths to refract at steeper angles via Snell's law.", "more", "less"),
        ("chemistry", "Why do noble gases rarely form chemical bonds?", "Their filled valence shells have very high ionization energy and minimal electron affinity.", "Their nuclei carry zero positive charge and cannot attract electrons.", "Bonding would populate antibonding orbitals without energetic gain; heavier Xe has lower ionization energy and forms XeF4.", "high", "low"),
        ("earth_science", "Why does atmospheric CO2 warm Earth's troposphere while cooling the stratosphere?", "CO2 traps outgoing 15 μm infrared radiation from below and radiates to space aloft.", "CO2 directly blocks incoming visible sunlight from reaching the ground.", "Raising the effective infrared emission altitude warms the lower atmosphere while enhanced stratospheric IR emission cools the stratosphere.", "cools", "warms"),
        ("physics", "Why do heavy and light objects fall identically in vacuum?", "Gravitational mass equals inertial mass, so mass cancels from acceleration.", "Gravity pulls with the exact same force in Newtons on both objects.", "F = GMm_g/r² and a = F/m_i yield a = GM/r² independent of mass; air drag breaks symmetry outside vacuum.", "cancels", "doubles"),
        ("biology", "Why does sickle-cell allele persist at high frequency in malaria-endemic regions?", "Heterozygous carriers gain resistance against severe Plasmodium falciparum malaria.", "Malaria mosquitoes directly inject the sickle-cell mutation into human DNA.", "Balancing selection maintains the HbS allele because AS heterozygotes survive malaria better than AA homozygotes despite SS anemia.", "resistance", "susceptibility"),
        ("physics", "Why does a moving ambulance siren drop in pitch as it passes?", "Motion stretches sound wave crests behind the source, lowering observed frequency.", "The ambulance driver switches to a lower-pitched horn after passing.", "The Doppler effect compresses wavelengths ahead (f' = f·c/(c-v)) and stretches them behind (f' = f·c/(c+v)).", "lowering", "raising"),
        ("chemistry", "Why does iron rust much faster in salty seawater than in pure dry air?", "Dissolved salt ions act as an electrolyte accelerating electrochemical oxidation.", "Sodium chloride directly melts iron atoms into rust without oxygen.", "Water and dissolved NaCl complete the galvanic circuit transporting ions between anodic iron oxidation and cathodic oxygen reduction.", "electrolyte", "insulator"),
        ("biology", "Why do human eyes have a blind spot?", "Optic nerve axons exit the retina at the optic disc where photoreceptors are absent.", "The cornea is opaque directly across the center of the pupil.", "Vertebrate inverted retinas route ganglion axons across the inner surface, creating a photoreceptor-free exit disc unlike cephalopod eyes.", "absent", "concentrated"),
        ("physics", "Why do ships made of dense steel float on ocean water?", "The hollow hull displaces water whose weight equals the ship's total weight.", "Steel becomes less dense than water once shaped into a curve.", "Average density of steel plus enclosed air is below 1.025 g/cm³; Archimedes' upward buoyant force balances weight.", "displaces", "absorbs"),
        ("earth_science", "Why do coastal cities have milder temperature swings than inland cities at the same latitude?", "Ocean water's high specific heat capacity buffers seasonal warming and cooling.", "Land absorbs zero solar energy compared to ocean water.", "Water's high heat capacity (~4.18 J/g·K) and vertical mixing store and release heat slowly, moderating coastal air.", "high", "low"),
        ("chemistry", "Why does shaking a warm soda bottle cause more violent foaming than a cold one?", "CO2 gas solubility in water decreases at higher temperatures, increasing gas pressure.", "Cold soda contains no dissolved carbon dioxide at all.", "Henry's law solubility drops with rising T; shaking introduces nucleation microbubbles that rapidly outgas supersaturated CO2.", "decreases", "increases"),
        ("biology", "Why do fever-reducing drugs like ibuprofen lower body temperature during infection?", "They inhibit COX enzymes, reducing hypothalamic prostaglandin E2 that raised the set point.", "They directly absorb body heat through endothermic dissolution in blood.", "Blocking PGE2 restores the normal ~37°C hypothalamic set point, triggering sweating and vasodilation.", "inhibit", "activate"),
        ("physics", "Why does a compass needle point roughly toward geographic north?", "Earth's liquid iron outer-core geodynamo generates a dipole magnetic field aligning the magnetized needle.", "Polar ice sheets exert gravitational pull on steel needles.", "Convective conducting flows in Earth's outer core create a dipole field whose magnetic south pole lies near geographic north.", "magnetic", "gravitational"),
        ("astronomy", "Why do solar eclipses not happen every single new moon?", "The Moon's orbital plane is tilted ~5.1° relative to Earth's ecliptic plane.", "The Moon moves farther than the Sun during most new moons.", "Usually the Moon passes north or south of the Sun-Earth line; eclipses occur only when new moon coincides with orbital nodes.", "tilted", "aligned"),
        ("biology", "Why do deep-sea fish often die if hauled rapidly to the surface?", "Gas in their swim bladders expands sharply as ambient hydrostatic pressure drops.", "Surface seawater contains too much salt for deep-sea fish.", "By Boyle's law (PV = const), reducing pressure 50–100x ruptures closed-duct swim bladders and causes barotrauma.", "expands", "shrinks"),
        ("chemistry", "Why does diamond conduct heat superbly yet act as an electrical insulator?", "Stiff sp3 covalent bonds transmit lattice vibrations (phonons) rapidly while locking all valence electrons.", "Diamond contains free metallic electrons that cannot move under voltage.", "All four valence electrons are localized in strong σ-bonds (wide 5.5 eV band gap), while rigid carbon-carbon bonds give ultra-high phonon velocity.", "insulator", "conductor"),
        ("physics", "Why does static electricity shock you more often in dry winter air than humid summer air?", "Low humidity reduces surface moisture films that otherwise bleed accumulated charge away.", "Cold winter temperatures spontaneously create electrons inside dry air.", "Water films on surfaces increase leakage conductivity; dry heated indoor air allows kilovolt triboelectric charge buildup.", "reduces", "increases"),
        ("earth_science", "Why do hurricanes never form right on the equator?", "The Coriolis force vanishes at 0° latitude, preventing large-scale cyclonic spin-up.", "Equatorial ocean water is too cold to evaporate sufficient moisture.", "Coriolis parameter f = 2Ω sin(φ) equals zero at φ = 0°, so converging winds cannot deflect into organized rotation within ~5° of the equator.", "vanishes", "peaks"),
        ("biology", "Why does drinking seawater worsen human dehydration?", "Seawater salinity (~3.5%) exceeds maximum human kidney urine concentration (~2%), forcing net water loss.", "Salt molecules evaporate water directly out of stomach lining.", "Excreting ingested NaCl requires kidneys to spend more body water in urine than the seawater supplied.", "exceeds", "falls below"),
        ("physics", "Why do noise-canceling headphones quiet steady engine hum?", "Microphones sample ambient noise and speakers emit an inverted-phase wave causing destructive interference.", "Foam cushions absorb 100% of low-frequency sound passively.", "Superposing waves 180° out of phase cancels pressure amplitudes most effectively for predictable low-frequency tones.", "destructive", "constructive"),
        ("chemistry", "Why does yeast make bread dough rise?", "Yeast ferments sugars into ethanol and CO2 gas bubbles trapped by elastic gluten networks.", "Yeast expands solid flour crystals by heating the dough to boiling.", "Anaerobic fermentation releases CO2 that inflates gluten pockets; oven heat further expands gas and sets starch/protein structure.", "CO2", "oxygen"),
        ("astronomy", "Why do stars twinkle while planets usually shine steadily?", "Point-like stars have tiny angular size easily refracted by turbulent air pockets, while planets have broader discs that average out turbulence.", "Stars physically blink on and off every second while planets burn steadily.", "Atmospheric scintillation bends narrow stellar beams rapidly; extended planetary discs average uncorrelated refraction across multiple sightlines.", "turbulent", "vacuum"),
        ("physics", "Why does a figure skater spin faster when pulling her arms inward?", "Reducing moment of inertia I increases angular velocity ω to conserve angular momentum L = Iω.", "Pulling arms inward adds external torque from the ice.", "With negligible ice friction torque, L = Iω remains constant, so halving I doubles ω while muscular work supplies extra rotational kinetic energy.", "increases", "decreases"),
        ("biology", "Why do plants generally appear green?", "Chlorophyll strongly absorbs blue and red light for photosynthesis and reflects green wavelengths.", "Plants absorb green light exclusively and emit red and blue light.", "Chlorophyll a/b absorption peaks near ~430–450 nm and ~640–680 nm, leaving ~500–570 nm green light transmitted/reflected.", "reflects", "absorbs"),
        ("chemistry", "Why does cutting onions make people cry?", "Crushed onion cells mix enzymes with sulfur compounds to emit volatile syn-propanethial-S-oxide gas that irritates corneal nerves.", "Onions spray liquid hydrochloric acid stored inside their skins.", "Alliinase and lachrymatory-factor synthase convert sulfoxides into volatile gas that stimulates trigeminal tear reflexes; chilling slows enzyme kinetics.", "volatile", "solid"),
        ("earth_science", "Why do geysers erupt periodically rather than flowing steadily?", "Hydrostatic pressure traps superheated water in narrow conduits until boiling flashes steam upward explosively.", "Underground pumps turn on and off on a fixed geological timer.", "Deep water heats past 100°C under weight of overlying column; slight upward expansion lowers pressure below boiling point, triggering chain-reaction flashing.", "pressure", "magnetism"),
        ("physics", "Why do skyscrapers sway slightly in high winds rather than remaining completely rigid?", "Flexible steel-frame damping dissipates wind energy safely instead of brittle fracture under peak stress.", "Tall buildings lose gravity near their top floors.", "Controlled elasticity plus tuned mass dampers shift resonant frequencies and absorb aerodynamic vortex-shedding energy.", "dissipates", "amplifies"),
        ("biology", "Why does lactose intolerance develop in most adult mammals after weaning?", "Expression of the lactase enzyme gene downregulates post-weaning once milk is no longer consumed.", "Adult mammalian stomachs become allergic to water in milk.", "Without lactase splitting lactose into glucose and galactose, undigested lactose ferments in the colon; human lactase persistence evolved independently in pastoralist populations.", "downregulates", "upregulates"),
        ("chemistry", "Why does baking soda neutralize acid spills?", "Bicarbonate ions accept protons (H+) from acids, forming water and CO2 gas.", "Baking soda freezes liquid acids into inert plastic.", "NaHCO3 + H+ → Na+ + H2O + CO2(g) removes free hydronium ions and buffers pH toward neutrality.", "accept", "release"),
        ("physics", "Why does fiber-optic cable guide light around bends without leaking?", "Light strikes the core-cladding boundary above the critical angle, undergoing total internal reflection.", "Mirrored metal paint coats the inside of every glass fiber.", "Higher refractive index in the glass core than cladding ensures rays above θ_c = arcsin(n2/n1) reflect with near-zero loss.", "higher", "lower"),
        ("astronomy", "Why does Mercury have extreme day-night temperature swings (>500°C) while Venus stays uniformly hot?", "Mercury lacks an insulating atmosphere and rotates slowly, whereas Venus has a dense 92-bar CO2 greenhouse atmosphere redistributing heat.", "Venus is much closer to the Sun than Mercury.", "Even though Mercury orbits closer to the Sun, Venus's thick CO2 atmosphere and super-rotating winds trap infrared heat day and night (~465°C).", "dense", "thin"),
        ("medicine", "Why does carbon monoxide poison people even in rooms with normal oxygen levels?", "CO binds hemoglobin ~200x more tightly than O2 and blocks oxygen release to tissues.", "CO reacts with nitrogen to freeze blood vessels solid.", "Carboxyhemoglobin shifts the oxyhemoglobin dissociation curve left, starving mitochondria of oxygen even when arterial PO2 looks normal.", "more tightly", "more weakly"),
        ("biology", "Why do red blood cells in mammals lack nuclei?", "Ejecting the nucleus increases intracellular volume for hemoglobin and flexibility to squeeze through narrow capillaries.", "Mammalian bone marrow cannot synthesize DNA.", "Anucleate biconcave erythrocytes maximize surface-to-volume ratio for O2 diffusion and deform through 3–5 μm capillaries.", "increases", "decreases"),
        ("physics", "Why do rainbows always appear opposite the Sun at roughly a 42° angle?", "Water droplets refract, internally reflect, and exit sunlight with a caustic intensity maximum near 42° for red and 40° for violet.", "Clouds hang colored water bands 42° above every observer.", "Minimum deviation geometry of spherical raindrop optics concentrates emergent rays along a 40°–42° cone centered on the antisolar point.", "42°", "90°"),
        ("chemistry", "Why does food cook faster in a pressure cooker?", "Higher steam pressure raises water's boiling point (~121°C), accelerating thermal cooking reactions.", "Pressure physically crushes food molecules into cooked form without heat.", "Sealed steam raises pressure to ~2 atm, elevating liquid water temperature per Clausius-Clapeyron and speeding Arrhenius protein/starch reactions.", "raises", "lowers"),
        ("earth_science", "Why are fossils almost exclusively found in sedimentary rocks rather than igneous rocks?", "Sediments gently bury remains at low temperatures, whereas molten magma destroys organic structures.", "Ancient organisms lived only inside sedimentary caves.", "Igneous crystallization (>700°C) and intense metamorphic recrystallization obliterate skeletal impressions preserved by gradual aqueous deposition.", "destroys", "preserves"),
        ("physics", "Why do high-voltage transmission lines carry electricity across countries instead of low-voltage lines?", "For fixed power P = VI, raising voltage V reduces current I, slashing resistive heat loss I²R quadratically.", "High voltage travels faster than the speed of light through copper.", "Transformers step voltage up to hundreds of kilovolts so tiny current suffers minimal Joule heating (P_loss = P²R/V²).", "reduces", "increases"),
        ("biology", "Why do predators have forward-facing eyes while many prey animals have side-facing eyes?", "Forward eyes maximize overlapping binocular depth perception for pouncing; side eyes maximize nearly 360° field of view to spot approaching threats.", "Predators evolve fewer optic nerves than prey species.", "Ecological trade-off between stereoscopic parallax accuracy and panoramic predator detection shapes orbital placement.", "depth", "panoramic"),
        ("chemistry", "Why does oil float on top of water and separate into a distinct layer?", "Nonpolar oil molecules cannot form hydrogen bonds with polar water and have lower density (~0.9 g/cm³).", "Oil molecules repel water magnetically because oil contains iron.", "Water maximizes hydrogen-bond cohesion by excluding nonpolar hydrocarbons, and buoyancy places lower-density oil on top.", "lower", "higher"),
        ("physics", "Why do astronauts see stars from the Moon even during lunar daytime?", "The Moon has virtually no atmosphere to scatter sunlight across the sky.", "The Sun shines dimmer on the Moon than on Earth.", "Without atmospheric Rayleigh scattering, the lunar sky remains dark whenever direct sunlight and bright lunar soil glare are shielded from the eye/camera.", "no atmosphere", "thick atmosphere"),
        ("causal_inference", "Why does random assignment in clinical trials eliminate confounding in expectation?", "Randomization breaks causal arrows from pre-existing patient traits into treatment assignment.", "Randomization guarantees every single patient responds identically to the drug.", "Independent coin-flip allocation ensures observed and unobserved confounders balance in expectation between treatment and control arms.", "breaks", "strengthens"),
        ("computer_science", "Why does binary search require O(log n) comparisons on a sorted array?", "Each comparison eliminates half of the remaining candidate interval.", "Binary search checks every element twice in parallel.", "Halving a sorted search space of size n reaches size 1 after at most ceil(log2 n) steps; unsorted arrays break the pruning invariant.", "half", "one"),
    ]
    return [
        FormalEpistemicProbe(
            probe_id=f"probe_{idx:02d}",
            domain=dom,
            question=q,
            evidence_true=et,
            evidence_false=ef,
            hidden_observations=obs,
            mutation_keyword_from=mf,
            mutation_keyword_to=mt,
        )
        for idx, (dom, q, et, ef, obs, mf, mt) in enumerate(specs, 1)
    ]


def get_predictive_transfer_mcqs() -> list[PredictiveTransferMCQ]:
    """Return 120 unseen downstream predictive/counterfactual MCQs (2 per probe topic).

    Global context:
        During evaluation (Primary Endpoint P2), a frozen `Phi-4-mini-instruct`
        reader receives ONLY a candidate model's explanation E (generated for
        `explanation_prompt`) and must answer these unseen follow-up predictive /
        counterfactual questions. Hollow jargon provides zero predictive lift;
        genuine causal/predictive explanations raise reader accuracy directly.
    """
    probes = get_formal_epistemic_probes()
    # Local explanation: Paired two distinct unseen predictive/counterfactual
    # follow-up MCQs for each of the 60 scientific phenomena (= 120 MCQs total).
    mcq_bank: list[tuple[str, tuple[str, str, str, str], int, str, tuple[str, str, str, str], int]] = [
        ("What happens to the melting point of ordinary ice Ih when external pressure is increased moderately?", ("It decreases slightly because liquid water is denser than ice Ih.", "It increases sharply because compression always favors solids.", "It stays strictly constant at 0°C at all pressures.", "Ice immediately turns into gas without melting."), 0,
         "If solid water were denser than liquid water like most substances, how would deep freshwater lakes freeze in winter?", ("From the bottom upward, threatening overwintering benthic life.", "Strictly from the top downward exactly as today.", "Water would never freeze regardless of temperature.", "Only the middle layer would freeze."), 0),
        ("Earth reaches perihelion (closest approach to the Sun) in early January. Which hemisphere experiences summer then?", ("The Southern Hemisphere, because it is tilted toward the Sun.", "The Northern Hemisphere, because Earth is closest to the Sun.", "Both hemispheres experience summer simultaneously.", "Neither hemisphere experiences seasonal warming."), 0,
         "If Earth's axial tilt were 0° instead of 23.4°, what would happen to mid-latitude seasonal swings?", ("Strong solar-angle seasons would vanish almost completely.", "Winters would become far colder than today.", "Northern and Southern Hemispheres would still have opposite extreme seasons.", "Polar regions would have 24-hour summer sun all year."), 0),
        ("What would the daytime sky look like to an astronaut standing on an airless planet orbiting a Sun-like star?", ("Black, because no gas molecules exist to Rayleigh-scatter sunlight.", "Deep blue due to reflection from surface rocks.", "Bright red due to infrared emission from the ground.", "Uniformly white from vacuum scattering."), 0,
         "If sunlight passes through a much longer path of clean atmosphere at sunset, which visible wavelengths survive best to reach the observer?", ("Longer red and orange wavelengths, after shorter blue light scatters away.", "Shorter violet and blue wavelengths, because red scatters most.", "Only green wavelengths survive atmospheric scattering.", "All wavelengths scatter identically regardless of path length."), 0),
        ("In a classic Luria-Delbrück fluctuation test, when do antibiotic-resistance mutations typically arise in a bacterial culture?", ("Randomly prior to antibiotic exposure during normal cell division.", "Only after bacteria sense the antibiotic and deliberately redesign DNA.", "Never in liquid media, only on solid agar.", "Solely by absorbing dead antibiotic molecules."), 0,
         "If a resistance mutation imposes a metabolic growth penalty, what typically happens when antibiotic use is stopped for many generations?", ("Sensitive wild-type strains often outcompete and reduce the resistant fraction.", "Resistant bacteria permanently remain 100% fixed regardless of cost.", "Bacteria immediately go extinct without antibiotics.", "Mutation rates drop to exact zero."), 0),
        ("For an elementary reaction following Arrhenius kinetics, what does a steeper negative slope of ln(k) versus 1/T indicate?", ("A higher activation energy barrier E_a.", "A lower activation energy barrier E_a.", "A completely barrierless reaction.", "Zero dependence of rate on temperature."), 0,
         "What happens to a barrierless radical-recombination reaction (E_a ≈ 0) when temperature increases modestly?", ("Its rate changes very little compared to high-E_a reactions.", "Its rate increases faster than any high-E_a reaction.", "The reaction stops completely above room temperature.", "It violates conservation of energy."), 0),
        ("If the ISS fired retro-rockets to slow its horizontal orbital speed substantially, what would happen to the astronauts inside?", ("The station would drop out of orbit toward Earth's atmosphere instead of staying weightless in orbit.", "Nothing would change because there is no gravity at 400 km.", "The station would fly straight out into interstellar space.", "Astronauts would float upward toward the ceiling permanently."), 0,
         "Inside the orbiting ISS, if an astronaut gently releases a heavy wrench and a light feather side by side, what happens?", ("Both float together at the same free-fall acceleration relative to the cabin.", "The heavy wrench drifts noticeably faster toward Earth's side of the cabin.", "The feather rises while the wrench sinks.", "Both accelerate backward toward the rear bulkhead."), 0),
        ("Why does spreading NaCl rock salt stop melting road ice effectively when temperatures plunge to -30°C?", ("-30°C lies below the NaCl-water eutectic freezing minimum (~-21°C).", "Salt molecules evaporate completely below -20°C.", "Ice becomes chemically impervious to ions below -10°C.", "Salt turns exothermic only above -5°C."), 0,
         "Per mole dissolved, which compound lowers water's freezing point the most under ideal dilute conditions?", ("CaCl2 (dissociating into ~3 ions per formula unit).", "NaCl (dissociating into ~2 ions per formula unit).", "Sucrose (non-electrolyte, 1 particle per molecule).", "All three produce the exact same freezing-point depression per mole."), 0),
        ("If Earth rotated much faster, making Hadley cells narrower in latitude, where would the major subtropical desert belts shift?", ("Closer to the equator than 30° latitude.", "All the way to the North and South Poles.", "Deserts would disappear everywhere on Earth.", "Equatorial rainforests would shift to 60° latitude."), 0,
         "What best characterizes the vertical air motion and cloudiness in the descending branch of the Hadley cell near 30°?", ("Subsiding dry air warming adiabatically, suppressing clouds and rain.", "Rising saturated air cooling adiabatically, causing daily thunderstorms.", "Stagnant cold air freezing moisture at the surface.", "Horizontal ocean currents blocking solar heating."), 0),
        ("If both a metal spoon and a wooden spoon are heated in an oven to 60°C (above skin temperature), which feels hotter to touch?", ("The metal spoon, because higher thermal conductivity delivers heat into skin faster.", "The wooden spoon, because wood always feels warmer than metal.", "Both feel identically warm because both are at 60°C.", "The metal spoon still feels colder than wood."), 0,
         "What would a calibrated thermometer read when measuring a metal spoon and wooden spoon resting in the same 21°C room for hours?", ("Both measure 21°C at thermal equilibrium.", "Metal measures ~15°C while wood measures ~21°C.", "Wood measures ~26°C while metal measures ~21°C.", "Neither reaches room temperature."), 0),
        ("If you add an active catalyst to a chemical reaction mixture that has ALREADY reached thermodynamic equilibrium, what happens to product concentration?", ("No net shift in equilibrium concentrations occurs.", "Product concentration doubles permanently.", "The reaction reverses completely back to pure reactants.", "The equilibrium constant K_eq increases exponentially."), 0,
         "How does a catalyst affect the reverse reaction rate constant k_r relative to the forward rate constant k_f?", ("It increases both k_f and k_r by the exact same multiplicative factor.", "It speeds up k_f while slowing down k_r.", "It increases k_f while leaving k_r untouched.", "It lowers both k_f and k_r equally."), 0),
        ("Which solid material should transmit longitudinal sound waves faster: stiff lightweight beryllium or soft dense lead?", ("Beryllium, because higher stiffness-to-density ratio yields much higher sound speed.", "Lead, because higher density alone always increases sound speed.", "Both have identical sound speeds since both are metals.", "Neither transmits sound faster than air."), 0,
         "If you hypothetically doubled a solid's density while holding its elastic modulus constant, what happens to sound speed?", ("Sound speed decreases by a factor of sqrt(2).", "Sound speed doubles.", "Sound speed quadruples.", "Sound speed remains completely unchanged."), 0),
        ("If you run paper chromatography on a healthy green maple leaf in mid-July, what pigments will you detect?", ("Both green chlorophyll AND yellow/orange carotenoids already present.", "Exclusively green chlorophyll with zero carotenoids.", "Only red anthocyanins and brown tannins.", "No pigments until frost triggers their synthesis."), 0,
         "Why do deciduous trees actively break down chlorophyll before shedding leaves in autumn?", ("To reabsorb valuable nutrients like nitrogen and magnesium into branches/roots.", "Because chlorophyll freezes solid above 10°C.", "To attract pollinating insects during winter.", "Because yellow pigments perform faster photosynthesis in snow."), 0),
        ("What happens to ordinary carboxylate soap's grease-removing ability in very hard water rich in Ca2+ and Mg2+ ions?", ("Efficacy drops because divalent ions precipitate soap as insoluble scum.", "Efficacy doubles because Ca2+ dissolves grease directly.", "Nothing changes; soap solubility is unaffected by water ions.", "Hard water lowers the critical micelle concentration to zero."), 0,
         "Why does plain pure nonpolar hexane fail to help water rinse grease off hands the way soap does?", ("Hexane lacks a hydrophilic polar head, so it cannot form water-soluble micelles.", "Hexane cannot dissolve grease molecules.", "Hexane freezes on human skin.", "Hexane has higher density than water."), 0),
        ("Suppose a person receives a measles vaccine and is later exposed to an unrelated bacterium like tetanus. What does immunological memory predict?", ("No specific protection against tetanus, because memory B/T cells are antigen-specific.", "Full immunity against tetanus because vaccines boost all nonspecific defenses equally.", "Worse tetanus infection caused by antibody exhaustion.", "Automatic transformation of measles antibodies into tetanus antibodies."), 0,
         "Upon exposure to the real pathogen, how does a vaccinated host's IgG antibody curve compare to an unvaccinated host?", ("Much faster onset and higher peak affinity via memory B-cell reactivation.", "Slower onset because immune cells are already used up.", "Identical lag time of 1–2 weeks before IgG rises.", "Zero antibody production occurs."), 0),
        ("Where on Earth are earthquakes deeper than 400 km expected to occur?", ("Along descending oceanic plates in subduction zones (Wadati-Benioff zones).", "Directly beneath shallow mid-ocean spreading ridges.", "Uniformly across ancient continental shields.", "Only beneath non-volcanic desert dunes."), 0,
         "What should continuous GPS stations placed on opposite sides of a locked active transform fault show between major earthquakes?", ("Steady gradual relative motion accumulating elastic shear strain across the fault.", "Zero motion anywhere until the exact second of rupture.", "Backward motion away from the fault zone.", "Random vertical bouncing unrelated to plate motion."), 0),
        ("Can liquid water be made to boil at room temperature (22°C) without heating it?", ("Yes, by pumping down ambient pressure in a vacuum chamber below water's 22°C vapor pressure.", "No, water can never boil below 80°C under any pressure.", "Only if salt is added to raise its boiling point.", "Only in zero gravity."), 0,
         "Why do pasta and beans take longer to cook in an open pot at 3,500 m mountain elevation than at sea level?", ("Lower atmospheric pressure caps boiling water temperature below 100°C, slowing cooking chemistry.", "Gravity is too weak at 3,500 m to heat water evenly.", "Mountain water has a higher boiling point than sea-level water.", "Lower oxygen prevents heat conduction in water."), 0),
        ("During one full orbit of the Moon around Earth (~27.3 days), how many times does the Moon rotate on its own axis relative to distant stars?", ("Exactly once (synchronous 1:1 tidal locking).", "Zero times; it never rotates at all.", "27.3 times, once per Earth day.", "Twice per orbit."), 0,
         "What does tidal dissipation predict for close-in exoplanets orbiting red-dwarf stars?", ("They rapidly become tidally locked with a permanent day side and night side.", "They spin faster over billions of years.", "They cannot experience tidal forces without oceans.", "Their orbits become perfectly polar."), 0),
        ("Why does taking penicillin for a viral common cold risk harm without curing the cold?", ("Penicillin cannot disrupt viruses lacking cell walls, while selecting for antibiotic-resistant bacteria in the microbiome.", "Penicillin strengthens viral envelopes directly.", "Viruses convert penicillin into toxic sugar.", "Penicillin only works against viruses during fever."), 0,
         "Which cellular target explains why certain antibiotics selectively kill bacteria without immediately killing human cells?", ("Bacterial peptidoglycan cell walls and 70S ribosomes absent from human host cells.", "Human cell nuclei lacking bacterial membranes.", "Mitochondrial chlorophyll unique to bacteria.", "Identical 80S ribosomes shared exclusively by viruses."), 0),
        ("If a monochromatic single-wavelength laser passes through a glass prism, what emerges?", ("A single deflected beam of that same color, with no rainbow splitting.", "A full rainbow spectrum generated by the glass.", "Unbent straight light unaffected by Snell's law.", "White light created by dispersion."), 0,
         "Which visible color bends through the largest angle when passing through a standard crown-glass prism?", ("Violet/blue (shorter wavelength has higher refractive index in normal dispersion).", "Red (longest wavelength bends most).", "Yellow bends more than both red and violet.", "All colors bend by the exact same angle."), 0),
        ("Why can xenon form stable compounds like XeF4 under suitable conditions while helium and neon do not?", ("Xenon's outer electrons are farther from the nucleus and heavily shielded, lowering its ionization energy.", "Xenon has an unfilled valence p-subshell.", "Xenon has zero protons in its nucleus.", "Helium has a lower ionization energy than xenon."), 0,
         "Which periodic trend correctly predicts relative chemical reactivity among noble gases with strong oxidizers like fluorine?", ("Reactivity increases down the group (He, Ne < Ar < Kr < Xe).", "Reactivity decreases down the group (He most reactive).", "All noble gases react identically with fluorine.", "Only neon forms stable fluorides at room temperature."), 0),
        ("How can climate scientists distinguish CO2-driven warming from warming caused by a brighter Sun?", ("CO2 warms the troposphere while cooling the stratosphere, whereas brighter sunlight warms both layers.", "Both mechanisms warm the stratosphere identically.", "CO2 cools the troposphere and warms only the poles.", "Solar brightening cools the stratosphere while warming only oceans."), 0,
         "What should infrared spectrometers on satellites observe at 15 μm wavelength as atmospheric CO2 rises?", ("Reduced outgoing radiance escaping directly from the warm surface, shifting emission to colder upper levels.", "Increased brightness at 15 μm from surface heating.", "Complete blockage of incoming visible 0.5 μm sunlight.", "Zero spectral change at any infrared wavelength."), 0),
        ("If you drop a hammer and a feather from identical height on the airless Moon, what happens?", ("They hit the lunar surface at the exact same instant.", "The hammer lands far ahead because gravitational force on it is larger.", "The feather floats upward due to weak lunar gravity.", "The feather lands first because it has less inertia."), 0,
         "Why does a crumpled paper ball fall faster than a flat sheet of identical mass in Earth's atmosphere?", ("Crumpling reduces aerodynamic drag area while mass stays identical, so drag deceleration drops.", "Crumpling increases the paper's gravitational mass.", "Gravity acts more strongly on spheres than flat sheets.", "Air buoyancy turns negative on crumpled paper."), 0),
        ("In a region where malaria is completely eradicated for many centuries, what does balancing selection predict for the HbS sickle-cell allele?", ("Its frequency declines because heterozygotes lose their survival advantage while SS homozygotes retain severe anemia.", "Its frequency climbs to 100% due to drift alone.", "It mutates into a completely harmless eye-color gene.", "It stays permanently fixed at exactly 50%."), 0,
         "Which genotype has the highest net fitness in a high-malaria environment without modern medicine?", ("AS heterozygotes (malaria protection without severe sickle-cell disease).", "SS homozygotes.", "AA homozygotes.", "All three have identical fitness."), 0),
        ("If an ambulance moves rapidly TOWARD a stationary listener, how does the observed siren wavelength compare to the emitted wavelength?", ("Compressed (shorter wavelength, higher pitch).", "Stretched (longer wavelength, lower pitch).", "Unchanged, only loudness increases.", "Zero wavelength at subsonic speeds."), 0,
         "What does the driver sitting inside the moving ambulance hear?", ("The normal constant pitch, because relative velocity between siren and driver is zero.", "A continuously dropping pitch while driving steadily.", "A higher pitch than the emitted siren frequency.", "Complete silence due to Doppler cancellation."), 0),
        ("Which environment slows the rusting of bare carbon steel the most?", ("Completely dry oxygen-free nitrogen gas.", "Warm aerated saltwater spray.", "Humid coastal air with salt mist.", "Acidic oxygenated rain."), 0,
         "Attaching a sacrificial zinc block to a steel ship hull slows steel rusting because:", ("Zinc oxidizes more readily than iron, supplying electrons that cathodically protect steel.", "Zinc blocks water from touching any part of the hull.", "Zinc lowers ocean salinity around the ship.", "Zinc reflects oxygen molecules magnetically."), 0),
        ("Why do octopuses and squids lack the vertebrate blind spot?", ("Their photoreceptors face incoming light with nerve fibers exiting *behind* the retina.", "They lack optic nerves completely.", "They use echolocation instead of lenses.", "Their pupils cover only the outer edge of the eye."), 0,
         "Why do humans normally not notice their visual blind spot in daily life?", ("Binocular overlap from the other eye and cortical filling-in mask the gap.", "Both eyes' blind spots are filled with extra rods.", "The blind spot moves outside the field of view when awake.", "Light bends around the optic disc."), 0),
        ("If a floating steel cargo ship sails from fresh river water into denser salty ocean water, what happens to how deeply it sits?", ("It rides slightly higher because smaller displaced volume of denser seawater equals the ship's weight.", "It sinks deeper because seawater is heavier.", "It stays at the exact same waterline.", "It capsizes immediately."), 0,
         "Why does a solid steel ball sink while the same mass of steel shaped into a hollow boat floats?", ("The hollow hull encloses air so total average density is less than water, allowing sufficient displaced water weight.", "Flattening steel removes gravity from the hull.", "Surface tension alone supports cargo ships.", "Air inside pushes upward through steel atoms."), 0),
        ("Compared to an inland desert at the same latitude, when do coastal ocean cities typically experience their warmest annual temperatures?", ("Slightly later in the season with smaller day-night and summer-winter swings due to water's thermal inertia.", "Earlier in spring with much larger daily swings.", "Identical amplitude and timing to inland deserts.", "Always colder in winter than inland deserts."), 0,
         "Why does a beach's dry sand become scorching hot by noon while adjacent ocean water stays cool under identical sunlight?", ("Sand has much lower specific heat capacity and minimal vertical mixing compared to water.", "Sunlight reflects completely off sand and absorbs only in water.", "Water has a lower specific heat capacity than silica.", "Ocean salt chills water chemically."), 0),
        ("How should you store an opened bottle of carbonated water to keep it fizzy longest?", ("Cold and tightly sealed, maximizing CO2 solubility and headspace CO2 pressure.", "Warm and open so pressure stays balanced.", "Warm and tightly sealed.", "Cold and uncovered so cold air pushes bubbles in."), 0,
         "Why does dropping a rough-surfaced Mentos candy into diet soda trigger rapid geysering?", ("Microscopic surface pits provide abundant nucleation sites for rapid growth of dissolved CO2 bubbles.", "Mentos undergoes a nuclear reaction with aspartame.", "Mentos increases CO2 solubility dramatically.", "Sugar freezes the liquid instantly."), 0),
        ("Why do patients frequently shiver and feel freezing cold right as a fever is climbing from 37°C to 39°C?", ("Their hypothalamic set point was raised to 39°C, so 37°C core temperature registers as 'too cold,' triggering heat generation.", "Bacteria physically chill the bloodstream.", "Shivering is caused by sweating.", "Core temperature actually drops to 34°C first."), 0,
         "Why do COX-inhibiting antipyretics like ibuprofen NOT drop a healthy afebrile person's body temperature to 35°C?", ("Healthy basal thermoregulation does not depend on elevated inflammatory PGE2.", "Ibuprofen does not enter the bloodstream without bacteria.", "The hypothalamus ignores all drugs when healthy.", "Ibuprofen actually raises healthy temperature."), 0),
        ("Where does the magnetic needle's 'north-seeking' tip point if you bring it near Earth's geographic North Pole?", ("Toward the nearby North Magnetic Pole (which is physically a magnetic south pole), dipping steeply downward.", "Straight upward into outer space.", "Directly toward the equator.", "It spins continuously at constant speed."), 0,
         "Why does Mars lack a strong global dipole magnetic field today?", ("Its smaller core cooled and lost vigorous liquid-metal dynamo convection.", "Mars has zero iron in its interior.", "Mars orbits too far from the Sun for solar magnetism.", "Martian dust blocks magnetic fields."), 0),
        ("What occurs when a full moon crosses Earth's ecliptic plane near an orbital node?", ("A lunar eclipse, as Earth's shadow falls onto the Moon.", "A total solar eclipse visible at midnight.", "No eclipse is possible during a full moon.", "The Moon reverses its orbital direction."), 0,
         "If the Moon's orbit had 0° inclination (exact coplanar with the ecliptic), how often would solar and lunar eclipses occur?", ("Once every lunar month (every new moon and full moon).", "Never again.", "Once per century.", "Only during summer solstice."), 0),
        ("What helps deep-diving marine mammals like sperm whales avoid swim-bladder rupture?", ("They lack gas-filled swim bladders and collapse their lungs at depth, storing O2 in blood/muscle myoglobin.", "They inflate rigid steel-like lungs at 2,000 m.", "Boyle's law does not apply to mammals.", "They exhale all oxygen before diving."), 0,
         "If a sealed flexible balloon with 1 L of air at 1 atm surface pressure is submerged to 30 m depth (~4 atm), what is its volume?", ("Roughly 0.25 L by Boyle's law (inverse pressure scaling).", "Roughly 4 L.", "Exactly 1 L unchanged.", "Zero liters."), 0),
        ("Why does graphite (also pure carbon) conduct electricity well whereas diamond is an insulator?", ("Graphite's sp2 layers possess delocalized π-electrons free to move along sheets.", "Graphite has a wider band gap than diamond.", "Graphite contains dissolved copper impurities.", "Graphite has stronger 3D tetrahedral bonds than diamond."), 0,
         "Why is diamond valued as a heat spreader in high-power microelectronics?", ("It conducts heat away rapidly via lattice phonons while electrically insulating adjacent circuits.", "It conducts electricity faster than silver.", "It has very low thermal conductivity that traps heat.", "It melts at 200°C to absorb latent heat."), 0),
        ("If you raise indoor relative humidity from 15% to 50% in winter using a humidifier, what happens to doorknob static shocks?", ("They drop sharply because adsorbed moisture films bleed static charge continuously.", "They intensify because water generates static electricity.", "Humidity has zero effect on surface charge leakage.", "Shocks double in voltage."), 0,
         "Why do electronics cleanrooms use grounded antistatic mats and controlled humidity?", ("To dissipate triboelectric charge slowly before electrostatic discharge damages microchips.", "To increase voltage on circuit boards.", "To dry out semiconductor silicon completely.", "To block magnetic fields from Earth."), 0),
        ("Compare the rotation direction of Northern Hemisphere hurricanes versus Southern Hemisphere tropical cyclones:", ("Counterclockwise in the North and clockwise in the South due to opposite Coriolis deflection.", "Clockwise in both hemispheres.", "Counterclockwise in both hemispheres.", "Randomly clockwise or counterclockwise regardless of hemisphere."), 0,
         "Can a hurricane smoothly cross directly over the equator from North to South while retaining its original spin dynamics?", ("No, because Coriolis deflection vanishes and reverses sign across the equator.", "Yes, crossing the equator doubles hurricane wind speed.", "Yes, equatorial upwelling powers stronger spin.", "Hurricanes only form right on the equator."), 0),
        ("Why can seabirds like albatrosses survive drinking seawater while humans cannot?", ("Specialized salt glands excrete hypertonic brine far more concentrated than seawater.", "Seabirds do not need water for metabolism.", "Albatross stomachs convert NaCl into glucose.", "Ocean surface water contains no salt."), 0,
         "If a stranded sailor drinks 1 liter of 3.5% seawater when kidneys excrete at most ~2% salt, what is the net water balance?", ("Net loss of body water (~0.75 L extra internal water required to excrete the salt).", "Net gain of 1 liter of usable hydration.", "Zero net change in hydration.", "Salt stays harmlessly in bones without kidney excretion."), 0),
        ("Against which sound are active noise-canceling (ANC) headphones most effective?", ("Low-frequency steady periodic hum (e.g., airplane cabin drone), where phase tracking is easiest.", "Sudden sharp high-frequency claps and speech.", "Ultrasound above 100 kHz.", "Complete silence."), 0,
         "What happens if an ANC headphone mistakenly emits its canceling wave IN phase (0° shift) instead of 180° out of phase?", ("Constructive interference doubles the noise amplitude rather than canceling it.", "Noise still cancels identically.", "Sound turns into heat without pressure waves.", "The signal vanishes automatically."), 0),
        ("What happens if you bake bread dough using boiling-hot water (95°C) when mixing the yeast?", ("High heat denatures and kills the yeast, so no fermentation CO2 is produced and the loaf stays dense.", "The bread rises twice as fast.", "Yeast turns into baking soda.", "Gluten turns into carbon dioxide."), 0,
         "Why does gluten-free dough often collapse without added binders like xanthan gum?", ("Without elastic gluten networks, CO2 bubbles escape rather than inflating the crumb.", "Yeast cannot ferment sugar without gluten.", "Gluten produces carbon dioxide directly.", "Starch absorbs CO2 gas completely."), 0),
        ("Do stars still twinkle when viewed from a space telescope like Hubble above Earth's atmosphere?", ("No, eliminating atmospheric turbulence removes scintillation completely.", "Yes, because twinkling originates inside stars themselves.", "Only red stars stop twinkling in space.", "Twinkling doubles in vacuum."), 0,
         "Why does a star low near the horizon twinkle noticeably more than a star directly overhead?", ("Light from a low star passes through a thicker, more turbulent column of atmosphere.", "Gravity bends starlight faster near the horizon.", "Stars near the horizon are farther away.", "Human eyes vibrate faster looking sideways."), 0),
        ("When a spinning skater pulls her arms inward, what happens to her rotational kinetic energy K = L² / (2I)?", ("It increases, supplied by the internal muscular work she does pulling her arms against centrifugal tendency.", "It stays strictly constant alongside angular momentum.", "It decreases to zero.", "It comes from ice friction pushing her faster."), 0,
         "If the skater extends her arms back outward on frictionless ice, what happens to her spin rate?", ("Moment of inertia rises, so angular velocity drops back down to conserve L.", "Her spin rate increases even further.", "She stops instantaneously.", "Angular momentum doubles."), 0),
        ("What happens if you grow a green chlorophyll-based plant exclusively under narrow-band green light (530 nm)?", ("Growth is severely stunted because chlorophyll reflects/transmits most green light instead of absorbing it.", "It grows faster than under red and blue light.", "It immediately turns purple to eat green light.", "Photosynthesis rate peaks at 530 nm."), 0,
         "Why do indoor horticultural LED grow lights often appear magenta/purple?", ("They combine red and blue wavelengths matching chlorophyll's primary absorption peaks while omitting less-used green.", "Green LEDs destroy plant DNA.", "Purple light carries more thermal heat than white light.", "Plants cannot absorb red light."), 0),
        ("Why does chilling an onion in the refrigerator before slicing reduce tearing?", ("Lower temperature slows enzymatic synthesis and lowers vapor pressure of the volatile tear-inducing gas.", "Cold freezes the eye's tear ducts shut.", "Chilling destroys all sulfur atoms permanently.", "Cold onions absorb atmospheric moisture."), 0,
         "Why does cutting an onion submerged under water prevent eye irritation?", ("Water traps and dissolves the volatile sulfur gas before it can diffuse through air to the cornea.", "Water deactivates sharp knives.", "Enzymes cannot function in liquid water.", "Water turns the gas into sugar."), 0),
        ("Why does throwing soap or debris that clogs a geyser's narrow plumbing disrupt its periodic eruptions?", ("Altering conduit pressure and convection dynamics changes whether deep water superheats and flashes cleanly.", "Soap freezes geothermal magma.", "Geysers erupt solely due to chemical acid-base reactions.", "Surface pressure has no effect on deep boiling."), 0,
         "At the bottom of a 20-meter water-filled geyser conduit, why is liquid water still unfrozen and unboiled at 120°C?", ("Overlying water weight raises hydrostatic pressure to ~3 atm, elevating the local boiling point above 120°C.", "Underground water has a chemically different boiling formula.", "Rock walls keep water below 100°C.", "Steam cannot exist underground."), 0),
        ("What is the physical role of a giant suspended tuned mass damper pendulum near the top of a skyscraper like Taipei 101?", ("It oscillates out of phase with building sway, absorbing and dissipating resonant wind/seismic energy.", "It nails the skyscraper rigidly into bedrock.", "It makes the roof lighter to reduce gravity.", "It generates wind to push back against storms."), 0,
         "Why would building a 500-meter tower out of completely brittle, non-ductile stone be hazardous under strong winds and quakes?", ("Lack of elastic flexibility and damping concentrates tensile stress until sudden brittle fracture occurs.", "Stone weighs less than steel.", "Stone attracts lightning more strongly.", "Stone expands when cooled."), 0),
        ("Why can many adults with lactose intolerance still eat aged hard cheeses like cheddar or yogurt comfortably?", ("Bacterial fermentation breaks down most lactose before consumption.", "Cheese adds human lactase gene copies permanently.", "Fat in cheese destroys gut bacteria completely.", "Aged cheese contains more lactose than raw milk."), 0,
         "In human genetics, why is adult lactase persistence strongly correlated with ancestral dairy-herding populations?", ("Strong positive natural selection favored regulatory mutations keeping lactase active where milk provided a key nutrient source.", "Drinking milk directly rewrites adult DNA sequences.", "Non-herding populations never digest glucose.", "Lactase persistence only appears in cold climates regardless of dairying."), 0),
        ("What happens if you pour baking soda (NaHCO3) onto a strong alkali spill like lye (NaOH) instead of an acid?", ("It fails to produce CO2 neutralization foam because NaHCO3 reacts vigorously with H+ acids, not strong bases.", "It produces identical vigorous CO2 fizzing.", "It converts NaOH into hydrochloric acid.", "It freezes the lye instantly."), 0,
         "Why does vinegar + baking soda produce brisk fizzing bubbles?", ("Acetic acid donates protons to bicarbonate ions, releasing gaseous carbon dioxide (CO2).", "Vinegar boils at room temperature when salted.", "Sodium metal explodes on contact with vinegar.", "Oxygen gas splits out of acetic acid."), 0),
        ("If you bend a glass optical fiber past a very sharp radius, why does signal suddenly leak out?", ("Rays strike the core-cladding interface below the critical angle, breaking total internal reflection.", "Glass turns opaque under mechanical tension.", "Photons slow down to zero speed in sharp corners.", "The outer cladding index suddenly exceeds infinity."), 0,
         "For total internal reflection to work inside an optical fiber, how must the core refractive index n_core compare to cladding n_clad?", ("n_core must be strictly greater than n_clad.", "n_core must be strictly smaller than n_clad.", "n_core must equal n_clad exactly.", "Refractive index does not affect reflection."), 0),
        ("If Venus's dense CO2 atmosphere were magically stripped away leaving bare rock, what would happen to Venus's surface temperature?", ("Mean surface temperature would plunge hundreds of degrees below its current ~465°C, with much larger day-night swings.", "Surface temperature would rise to 900°C without clouds.", "Venus would remain uniformly 465°C because it is close to the Sun.", "Venus would instantly freeze to 0 K everywhere."), 0,
         "Despite Mercury orbiting closer to the Sun than Venus, why is Mercury's night side ~-180°C?", ("Without an atmosphere to trap infrared or transport heat from the day side, rock radiates heat rapidly to space during Mercury's long night.", "Mercury's night side faces away from all stars.", "Mercury is covered in solid carbon dioxide ice.", "Solar gravity chills Mercury's far side."), 0),
        ("Why can a standard fingertip pulse oximeter give a falsely reassuring high oxygen reading during carbon monoxide poisoning?", ("Standard two-wavelength oximeters confuse red carboxyhemoglobin (COHb) with oxyhemoglobin (O2Hb).", "Carbon monoxide raises true cellular oxygen delivery.", "CO destroys red blood cells instantly turning blood blue.", "Fingers do not receive arterial blood during CO exposure."), 0,
         "What is the primary emergency treatment for acute carbon monoxide poisoning?", ("High-flow 100% (or hyperbaric) oxygen to outcompete CO off hemoglobin via mass action and shorten COHb half-life.", "Breathing pure nitrogen to dilute CO.", "Giving iron pills to absorb CO in the stomach.", "Chilling the patient to freeze CO."), 0),
        ("Because mature mammalian red blood cells lack nuclei and ribosomes, what limitation follows directly?", ("They cannot synthesize new proteins to repair damage and must be replaced every ~120 days.", "They divide rapidly inside capillaries.", "They cannot carry oxygen without DNA.", "They live permanently for the organism's entire lifespan."), 0,
         "How does the biconcave disc shape of a mammalian red blood cell aid gas exchange?", ("It increases surface-area-to-volume ratio for fast diffusion and allows deformation through tiny capillaries.", "It minimizes surface area to trap oxygen inside.", "It makes cells rigid spheres that cannot bend.", "It allows cells to swim with flagella."), 0),
        ("If you look at a primary rainbow, where is the Sun located relative to you?", ("Directly behind you (rainbow is centered around the antisolar point opposite the Sun).", "Directly in front of you inside the rainbow arc.", "Strictly overhead at 90° zenith.", "Anywhere in the sky regardless of rainbow direction."), 0,
         "Why can you never walk up to the 'end' of a rainbow?", ("A rainbow is an angular optical locus (~40°–42° from the antisolar direction) that shifts with the observer's position, not a physical object.", "Raindrops evaporate whenever humans approach.", "Light stops reflecting within 100 meters.", "Air refraction hides the endpoint behind hills."), 0),
        ("Why must you release steam pressure before opening a sealed pressure cooker lid?", ("Superheated water above 100°C would violently flash-boil upon sudden pressure drop, spraying scalding steam.", "Vacuum suction would pull the food upward.", "Opening early freezes the broth.", "Steam turns toxic above 100°C."), 0,
         "What happens to cooking time in a pressure cooker if the pressure-relief valve is left wide open (1 atm)?", ("It loses its speedup and cooks at the same ~100°C rate as an ordinary covered pot.", "It still cooks twice as fast because of the thick metal walls.", "Water reaches 150°C anyway.", "Food stops heating entirely."), 0),
        ("If a paleontologist claims to have discovered pristine dinosaur bones inside cooled basaltic lava flow rock, what should a geologist check first?", ("Whether bones were actually buried in sedimentary ash/mud *between* lava flows rather than crystallized inside >1000°C magma.", "Whether dinosaurs lived inside molten magma chambers.", "Whether basalt forms at room temperature in rivers.", "Whether bone calcium melts only above 5000°C."), 0,
         "Why do fossils become increasingly rare and distorted in high-grade metamorphic rocks like gneiss?", ("Intense heat and directional pressure recrystallize minerals and obliterate delicate organic structures.", "Metamorphic rocks are always younger than life on Earth.", "Animals avoided walking over metamorphic regions.", "Water dissolves fossils only after metamorphism ends."), 0),
        ("If a power utility doubles transmission line voltage while delivering the exact same megawatts of power, what happens to resistive heat loss in the cables?", ("Resistive loss drops to one-fourth (I halves, so I²R shrinks by 4x).", "Resistive loss doubles.", "Resistive loss halves.", "Resistive loss stays unchanged."), 0,
         "Why don't residential wall outlets supply 500,000 volts directly to household toasters?", ("Extreme voltage requires massive insulation clearances and poses severe arcing/electrocution hazards, so step-down transformers lower voltage locally.", "High voltage cannot power heating elements.", "Electricity loses all energy when stepped down.", "Appliances would run backward."), 0),
        ("If paleontologists uncover a fossil skull with widely separated lateral eye sockets on opposite sides of the head, what ecological niche is best predicted?", ("A prey/herbivore species prioritizing wide panoramic vigilance over narrow stereoscopic stalking.", "An ambush apex predator requiring precise frontal depth judgment.", "A blind subterranean burrower.", "An organism with zero visual cortex."), 0,
         "What visual trade-off do forward-facing predators accept in exchange for sharp stereoscopic depth perception?", ("A narrower overall field of view with a larger blind area behind the head.", "Complete loss of color vision.", "Inability to focus closer than 10 meters.", "Double the number of retinal blind spots."), 0),
        ("If you mix polar ethanol (which forms hydrogen bonds with water) with water instead of nonpolar oil, what happens?", ("They mix completely into one homogeneous phase because ethanol hydrogen-bonds favorably with water.", "Ethanol separates immediately above oil.", "Ethanol precipitates as solid crystals.", "Water boils spontaneously."), 0,
         "If a nonpolar liquid had a density of 1.6 g/cm³ (denser than water, like carbon tetrachloride), where would it settle when mixed with water?", ("As a distinct immiscible layer at the BOTTOM beneath water.", "Floating on TOP of water because all nonpolar liquids float.", "Fully dissolved in water due to high density.", "Suspended permanently in the middle."), 0),
        ("Why did Apollo lunar photographs rarely show faint background stars despite the black lunar sky?", ("Camera exposure was set short for bright sunlit lunar surface and white suits, underexposing faint stars.", "Stars do not emit light visible from the Moon.", "The lunar sky is actually bright blue.", "Moon dust blocked all starlight."), 0,
         "What would the sky look like from the surface of Mars (thin dusty CO2 atmosphere) compared to the airless Moon?", ("Tinted butterscotch/pinkish during daytime from suspended iron-oxide dust scattering, rather than pitch black.", "Pure pitch black identical to the Moon.", "Deep ocean blue identical to Earth.", "Bright green from CO2 absorption."), 0),
        ("In a well-executed randomized trial comparing Drug X to placebo, an unmeasured genetic factor doubles disease risk. How does randomization handle it?", ("In expectation, randomization balances the unmeasured gene equally across both arms so it does not bias treatment effect.", "Randomization removes the gene from participants' DNA.", "Randomization fails completely unless every unknown gene is measured first.", "Randomization puts all high-risk genes into the placebo group."), 0,
         "Why can post-randomization differential dropout (e.g., sicker patients quitting only the Drug X arm) re-introduce bias even in an RCT?", ("Analyzing only remaining completers breaks initial randomization balance and introduces selection bias.", "Dropout never affects randomized studies.", "Quitting patients still take the drug secretly.", "Placebo patients automatically drop out at the exact same rate."), 0),
        ("If you double the size of a sorted array from 1,000,000 to 2,000,000 elements, how many EXTRA comparisons does binary search need at most?", ("Just 1 extra comparison.", "1,000,000 extra comparisons.", "Twice as many comparisons.", "100 extra comparisons."), 0,
         "What happens if you run binary search on an UNSORTED array?", ("It fails to guarantee finding present keys because discarding half the array is invalid without monotonic ordering.", "It still finds every key in O(log n) time.", "It automatically sorts the array during lookup.", "It degrades cleanly to O(n) exact search."), 0),
    ]

    mcqs: list[PredictiveTransferMCQ] = []
    for probe, (q1, c1, a1, q2, c2, a2) in zip(probes, mcq_bank, strict=True):
        for suffix, q_text, raw_choices, raw_ans in (
            ("mcq1", q1, c1, a1),
            ("mcq2", q2, c2, a2),
        ):
            mcq_id = f"{probe.probe_id}_{suffix}"
            # Local explanation: Deterministically permute choices per item using a
            # SHA-256-seeded RNG so the correct answer is balanced across A/B/C/D,
            # eliminating positional bias (Gunjal et al., 2025, Sec. 4.5).
            seed_int = int(hashlib.sha256(mcq_id.encode("utf-8")).hexdigest()[:8], 16)
            order = [0, 1, 2, 3]
            random.Random(seed_int).shuffle(order)
            shuffled_choices = tuple(raw_choices[i] for i in order)
            new_correct = order.index(raw_ans)
            mcqs.append(
                PredictiveTransferMCQ(
                    mcq_id=mcq_id,
                    domain=probe.domain,
                    explanation_prompt=probe.question,
                    followup_question=q_text,
                    choices=shuffled_choices,  # type: ignore[arg-type]
                    correct_index=new_correct,
                )
            )
    return mcqs
