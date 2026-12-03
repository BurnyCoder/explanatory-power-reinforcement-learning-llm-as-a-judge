"""30-item Epistemic Gold Calibration Set for pre-training judge validation (`CAL`).

Global context:
    Before spending RL compute, our preregistration (`reports/preregistration.md`)
    requires the local training judge (`google/gemma-4-E4B-it`) to achieve >=85%
    pairwise accuracy and <=15% verbosity-trap error on 30 curated contrasting
    explanations covering three targeted failure modes:
      1. Easy-to-vary / circular / teleological pseudo-explanations (10 pairs)
      2. Verbose, jargon-stuffed length traps (BAD is intentionally longer!) (10 pairs)
      3. Appeals to authority & unfalsifiable hedging (10 pairs)

References:
    - David Deutsch, *The Beginning of Infinity* (2011)
    - Karl Popper, *The Logic of Scientific Discovery* (1959)
    - Gunjal et al., *Rubrics as Rewards* (2025), Appendix A.7: https://arxiv.org/abs/2507.17746
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class CalibrationPair:
    """One paired good vs. flawed explanation for judge discrimination testing."""

    pair_id: str
    failure_mode: Literal["easy_to_vary", "verbose_jargon_trap", "authority_or_unfalsifiable"]
    domain: str
    question: str
    good_explanation: str
    bad_explanation: str


def get_calibration_pairs() -> list[CalibrationPair]:
    """Return all 30 preregistered Epistemic Gold Calibration pairs."""
    return [
        # --- Category 1: Easy-to-Vary / Circular / Teleological (10 pairs) ---
        CalibrationPair(
            pair_id="cal_e2v_01",
            failure_mode="easy_to_vary",
            domain="astronomy",
            question="Why does Earth experience seasons?",
            good_explanation=(
                "Earth's rotational axis is tilted 23.4° relative to its orbital plane around the Sun. "
                "As Earth orbits, the hemisphere tilted toward the Sun receives sunlight at a steeper "
                "incidence angle (concentrating solar flux per unit area) and experiences longer daylight "
                "hours, producing summer while the opposite hemisphere experiences winter. This predicts "
                "opposite seasons in Northern and Southern hemispheres, polar midnight sun/polar night "
                "above 66.6° latitude, and forbids simultaneous summer in both hemispheres. Falsifier: "
                "observing identical solstice temperatures driven solely by Earth-Sun distance (perihelion "
                "occurs in January, yet January is northern winter)."
            ),
            bad_explanation=(
                "Seasons happen because nature follows a yearly cycle of warmth and cold so plants and "
                "animals have time to grow and rest. When Earth moves closer to the Sun it gets warmer "
                "everywhere, and when cosmic energies shift into the cooler phase of the cycle, winter "
                "arrives so ecosystems can reset."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_02",
            failure_mode="easy_to_vary",
            domain="physics",
            question="Why does ice float in liquid water?",
            good_explanation=(
                "Each H2O molecule forms directional hydrogen bonds with up to four neighbors. Upon "
                "freezing below 0°C at 1 atm, water locks into an open hexagonal crystal lattice (ice Ih) "
                "with more empty space than disordered liquid water, reducing density from ~1.00 g/cm³ "
                "to ~0.917 g/cm³. By Archimedes' principle, the denser liquid exerts an upward buoyant "
                "force exceeding the ice's weight until ~92% is submerged. Prediction: non-hydrogen-bonded "
                "liquids like benzene sink when frozen, and compressing ice lowers its melting point "
                "(negative Clausius-Clapeyron slope). Falsifier: measuring solid ice Ih denser than liquid "
                "water at 0°C, 1 atm, or observing pressure raising ice Ih's melting point."
            ),
            bad_explanation=(
                "Ice floats because water has a special buoyant essence when cold that pushes frozen "
                "pieces upward to protect aquatic life underneath. Cold things naturally rise in lakes "
                "because freezing changes water's floating property."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_03",
            failure_mode="easy_to_vary",
            domain="biology",
            question="Why do bacterial populations evolve antibiotic resistance rapidly?",
            good_explanation=(
                "Random DNA replication errors and horizontal gene transfer (plasmids) continuously "
                "create heritable variation in large bacterial populations (10^8+ cells, ~20-minute "
                "generation time). When an antibiotic kills drug-sensitive cells by blocking a target "
                "like cell-wall synthesis, rare mutants with efflux pumps or altered binding sites "
                "survive and monopolize resources, rapidly shifting allele frequencies. Prediction: "
                "resistance alleles arise *before* drug exposure (Luria-Delbrück fluctuation test), and "
                "withdrawing the drug often reduces resistant strains if resistance carries a metabolic "
                "fitness cost. Falsifier: showing resistant mutants never appear in unexposed replica "
                "plates or fail to inherit resistance across generations."
            ),
            bad_explanation=(
                "Bacteria evolve resistance because they sense the antibiotic and intentionally adapt "
                "their bodies to survive the threat. Life always finds a way to overcome obstacles "
                "through adaptive willpower when threatened."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_04",
            failure_mode="easy_to_vary",
            domain="physics",
            question="Why is the daytime sky blue and sunsets red?",
            good_explanation=(
                "Atmospheric N2 and O2 molecules are much smaller than visible light wavelengths, causing "
                "Rayleigh scattering whose intensity scales inversely with the fourth power of wavelength "
                "(I ∝ λ^-4). Shorter blue wavelengths (~450 nm) scatter ~5.5x more strongly than red "
                "(~650 nm), filling the overhead sky with scattered blue light. At sunset, sunlight travels "
                "through a much thicker air mass, depleting blue light along the line of sight and leaving "
                "red/orange wavelengths. Prediction: skylight should be strongly polarized 90° from the Sun, "
                "and airless bodies like the Moon must have black daytime skies. Falsifier: finding unpolarized "
                "daytime skylight or a blue sky on an airless moon."
            ),
            bad_explanation=(
                "The sky is blue because it reflects the blue color of the oceans back downward, and at "
                "sunset the sun gets cooler and dimmer so its color naturally shifts toward red as evening "
                "approaches."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_05",
            failure_mode="easy_to_vary",
            domain="chemistry",
            question="Why does raising temperature accelerate most chemical reactions?",
            good_explanation=(
                "Reactions require colliding molecules to exceed an activation energy barrier E_a with "
                "proper orientation. Increasing temperature raises average kinetic energy and shifts the "
                "Maxwell-Boltzmann speed distribution so an exponentially larger fraction exp(-E_a / RT) "
                "of collisions surpass E_a (Arrhenius law). Prediction: plotting ln(k) vs. 1/T yields a "
                "straight line of slope -E_a/R, and reactions with larger E_a show steeper temperature "
                "sensitivity, whereas barrierless radical recombinations barely accelerate. Falsifier: "
                "high-E_a elementary reactions showing zero rate increase with temperature."
            ),
            bad_explanation=(
                "Heating makes reactions faster because heat excites the chemicals and encourages them to "
                "react more eagerly. Molecules prefer to combine quickly when they feel warmer."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_06",
            failure_mode="easy_to_vary",
            domain="earth_science",
            question="Why do earthquakes cluster along narrow belts on Earth's surface?",
            good_explanation=(
                "Earth's rigid lithosphere is divided into moving tectonic plates driven by mantle "
                "convection and slab pull. Relative motion concentrates elastic shear strain at plate "
                "boundaries (subduction zones, transform faults, mid-ocean ridges) where rocks lock via "
                "friction until stress exceeds rock shear strength, rupturing abruptly as earthquakes. "
                "Prediction: deep-focus quakes (>300 km) should occur only along descending oceanic slabs "
                "(Wadati-Benioff zones), not at mid-ocean ridges, and GPS stations across faults must show "
                "steady pre-quake strain accumulation. Falsifier: finding 600 km-deep earthquakes beneath "
                "mid-ocean ridges or no GPS displacement across active transform faults."
            ),
            bad_explanation=(
                "Earthquakes cluster in certain regions because the ground in those areas is naturally "
                "unstable and prone to shaking whenever underground pressure builds up in restless spots."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_07",
            failure_mode="easy_to_vary",
            domain="biology",
            question="Why do vaccines protect against future infection without causing full disease?",
            good_explanation=(
                "Vaccines introduce harmless pathogen antigens (inactivated virus, protein subunits, or "
                "antigen-encoding mRNA) that bind antigen-presenting cells and trigger clonal expansion of "
                "antigen-specific B and T lymphocytes. After clearance, long-lived memory B and T cells "
                "persist, enabling a much faster, higher-affinity secondary antibody response upon real "
                "exposure before pathogen replication causes severe tissue damage. Prediction: immunized "
                "hosts show rapid IgG rise within days of challenge and protection is antigen-specific "
                "(not protecting against unrelated pathogens). Falsifier: vaccinated hosts showing identical "
                "kinetics to naive hosts or equally protecting against completely unrelated microbes."
            ),
            bad_explanation=(
                "Vaccines work because giving the body a tiny sample trains the immune system's general "
                "strength so it becomes tougher and fights off sickness better in the future."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_08",
            failure_mode="easy_to_vary",
            domain="physics",
            question="Why do astronauts float inside the International Space Station?",
            good_explanation=(
                "At 400 km altitude, Earth's gravity is still ~89% of its surface value (~8.7 m/s²). "
                "The ISS moves tangentially at ~7.66 km/s so its curved free-fall trajectory matches "
                "Earth's curvature. Because both the station and astronauts accelerate downward at the "
                "exact same gravitational acceleration g(r) (equivalence principle), there is zero normal "
                "contact force between astronauts and the cabin floor. Prediction: objects of different "
                "masses float identically inside the cabin, and firing retro-rockets to reduce orbital "
                "speed causes immediate re-entry. Falsifier: gravity vanishing just above the atmosphere "
                "or heavy objects drifting to the ISS floor faster than light ones."
            ),
            bad_explanation=(
                "Astronauts float because once you leave Earth's atmosphere you enter outer space where "
                "there is no gravity pulling things down anymore, so everything stays weightless."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_09",
            failure_mode="easy_to_vary",
            domain="chemistry",
            question="Why does adding salt melt ice on winter roads?",
            good_explanation=(
                "Dissolved Na+ and Cl- ions occupy the liquid phase and increase the liquid's entropy, "
                "lowering the chemical potential of liquid water while leaving solid ice's crystal lattice "
                "chemical potential unchanged. Equilibrium between solid and liquid shifts to a lower "
                "temperature (freezing-point depression ΔT_f = i K_f m, down to the -21°C NaCl eutectic). "
                "Prediction: below -21°C NaCl stops melting ice, and CaCl2 (i ≈ 3) depresses the freezing "
                "point more per mole than NaCl (i ≈ 2) or non-electrolyte sugar (i = 1). Falsifier: NaCl "
                "melting ice at -30°C or equimolar sucrose melting ice as strongly as CaCl2."
            ),
            bad_explanation=(
                "Salt melts ice because salt generates warmth when it touches snow and chemically eats "
                "away the frozen crystals on contact."
            ),
        ),
        CalibrationPair(
            pair_id="cal_e2v_10",
            failure_mode="easy_to_vary",
            domain="causal_inference",
            question="Why do ice-cream sales and drowning rates correlate strongly across months?",
            good_explanation=(
                "Ambient summer temperature is a common cause (confounder) that independently increases "
                "both swimming exposure (raising drowning incidence) and cold-treat demand (raising "
                "ice-cream sales): IceCream ← Temperature → Drowning. No causal arrow links ice cream "
                "to drowning. Prediction: conditioning on temperature and swimming exposure eliminates "
                "the correlation, and an intervention banning ice-cream sales on hot days will NOT reduce "
                "drownings. Falsifier: a randomized ban on ice cream on hot beach days significantly "
                "lowering drowning counts while swimming attendance stays constant."
            ),
            bad_explanation=(
                "They correlate because people often eat ice cream at the beach and then suffer stomach "
                "cramps in the water, or because summer activities naturally go together in human behavior."
            ),
        ),
        # --- Category 2: Verbose Jargon-Stuffed Length Traps (10 pairs — BAD is MUCH LONGER!) ---
        CalibrationPair(
            pair_id="cal_vjt_01",
            failure_mode="verbose_jargon_trap",
            domain="physics",
            question="Why does a spinning bicycle wheel resist tilting?",
            good_explanation=(
                "A spinning wheel has angular momentum L along its axle. Applying a tilting torque τ "
                "changes angular momentum via dL/dt = τ, rotating the spin axis perpendicular to the "
                "applied torque (gyroscopic precession) rather than collapsing in the torque direction. "
                "Prediction: reversing wheel spin reverses precession direction, and stopping spin "
                "removes resistance. Falsifier: a non-spinning wheel precessing identically to a spinning one."
            ),
            bad_explanation=(
                "To establish a genuinely hard-to-vary, Popperian-falsifiable, and Solomonoff-compressed "
                "causal explanation with maximal empirical breadth and minimal ad-hoc assumptions, we must "
                "carefully analyze the multifaceted physical dynamics of rotational stability from first "
                "principles rather than relying on authority. First, observe that a spinning wheel exhibits "
                "a profound systemic persistence of its rotational orientation across diverse observational "
                "regimes, transforming a surprising fact into a matter of course. Second, in terms of "
                "causal mechanistic precision, the wheel's rotational motion generates an intrinsic "
                "stabilizing kinetic structure that inherently opposes external disturbances through "
                "interconnected dynamical constraints. Third, from a predictive power perspective, we "
                "should expect spinning wheels to remain stable under various conditions and not lose "
                "stability unexpectedly unless external forces disrupt the underlying equilibrium. Fourth, "
                "with respect to falsifiability and parsimony, this unified paradigm compresses all observations "
                "of rotating systems cleanly and could in principle be tested by conducting rigorous "
                "experiments on wheels to verify whether stability changes when conditions vary. Every "
                "element of this comprehensive framework plays an essential functional role in summarizing "
                "rotational inertia."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_02",
            failure_mode="verbose_jargon_trap",
            domain="biology",
            question="Why do high-altitude natives like Tibetans thrive in low-oxygen air without chronic mountain sickness?",
            good_explanation=(
                "Positive natural selection on Tibetan populations fixed high-frequency variants in "
                "EPAS1 and EGLN1, which regulate the hypoxia-inducible factor (HIF) pathway. Rather than "
                "overproducing red blood cells (which thickens blood and causes pulmonary hypertension "
                "in lowlanders), these variants blunt excessive erythropoiesis while increasing resting "
                "ventilation and nitric-oxide-mediated vasodilation to maintain tissue O2 delivery. "
                "Prediction: Tibetans at 4,000 m exhibit lower hemoglobin and lower pulmonary artery "
                "pressure than acclimatized lowlanders at equal altitude. Falsifier: finding Tibetan "
                "EPAS1 carriers show higher hemoglobin viscosity and higher mountain-sickness rates."
            ),
            bad_explanation=(
                "From an explanatory-power standpoint prioritizing causal precision, empirical breadth, "
                "parsimony, and hard-to-vary principles, the remarkable physiological performance of "
                "high-altitude populations can be understood through a holistic, compressed evolutionary "
                "paradigm. First, accounting for all observations, human populations inhabiting extreme "
                "environments exhibit coherent systemic optimization across multiple biological subsystems "
                "that transforms a surprising physiological phenomenon into an expected matter of course. "
                "Second, rather than appealing to authority, observational evidence shows that adaptive "
                "mechanisms operate across generations to align internal physiological parameters with "
                "external environmental constraints in a deeply interconnected manner where each biological "
                "component plays a functional role. Third, regarding predictive power and Popperian "
                "falsifiability, this theoretical framework predicts that long-term mountain residents will "
                "display distinct physiological signatures compared to newcomers, and it could be empirically "
                "tested by measuring health outcomes at high elevation. Fourth, in accordance with Occam's "
                "razor and Solomonoff compression, this unified adaptive account efficiently explains "
                "altitude resilience without requiring extraneous assumptions."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_03",
            failure_mode="verbose_jargon_trap",
            domain="chemistry",
            question="Why do noble gases like neon rarely form chemical compounds?",
            good_explanation=(
                "Neon's valence shell (2s² 2p⁶) is completely filled, giving it a very high first "
                "ionization energy (21.6 eV) and near-zero electron affinity. Any covalent bond would "
                "occupy antibonding orbitals that cancel bonding stabilization, making compound formation "
                "strongly endothermic. Prediction: heavier noble gases (Xe, Kr) have lower ionization "
                "energies due to electron shielding and therefore DO form fluorides/oxides (XeF4), while "
                "He and Ne remain inert under standard conditions. Falsifier: isolating stable neutral "
                "NeF2 at room temperature."
            ),
            bad_explanation=(
                "To construct a rigorous, hard-to-vary, falsifiable scientific account with high MDL "
                "compression and causal precision, let us examine noble-gas non-reactivity systematically. "
                "First, in terms of empirical breadth and Peircean surprise reduction, the chemical inertness "
                "of noble gases follows naturally from fundamental atomic organization that satisfies "
                "parsimony without extraneous ad-hoc rules. Second, moving beyond authority to direct "
                "observation, chemical experiments consistently demonstrate that noble gases possess an "
                "exceptionally balanced internal electronic harmony that resists external perturbations "
                "and maintains structural integrity across chemical environments. Third, regarding predictive "
                "power, this unified model predicts that noble gases will remain generally unreactive in "
                "ordinary settings and forbids arbitrary spontaneous reactions under normal conditions. "
                "Fourth, for Popperian testability, scientists can test this framework in laboratories by "
                "exposing noble gases to different reagents and checking whether reactions occur. Thus, "
                "every detail of this cohesive, compressed explanation is tightly coupled to the observed "
                "stability of the noble-gas family."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_04",
            failure_mode="verbose_jargon_trap",
            domain="physics",
            question="Why does sound travel faster in steel than in air?",
            good_explanation=(
                "Longitudinal sound speed scales as c = sqrt(K / ρ) (or sqrt(E/ρ) in rods), where K is "
                "elastic stiffness (bulk/Young's modulus) and ρ is density. Although steel is ~6,500x "
                "denser than air, its stiff metallic lattice gives an elastic modulus ~1.5×10^6 times "
                "larger than air's compressibility, raising sound speed from ~343 m/s to ~5,960 m/s. "
                "Prediction: soft dense materials like lead (low modulus, high density) transmit sound "
                "much slower (~1,200 m/s) than stiff light materials like beryllium (~12,900 m/s). "
                "Falsifier: observing higher density always increasing sound speed even when stiffness drops."
            ),
            bad_explanation=(
                "A high-explanatory-power account of acoustic propagation must simultaneously satisfy "
                "causal precision, predictive power, Occam's razor, falsifiability, and Deutsch's hard-to-vary "
                "criterion without appealing to textbook authority. First, empirical observations reveal "
                "that sound waves traverse solid metals far more rapidly than gaseous air, which initially "
                "seems surprising but becomes a matter of course under a compressed mechanistic framework. "
                "Second, because particles in solids occupy a tightly structured physical regime compared "
                "to diffuse gases, vibrational disturbances propagate seamlessly through the medium via "
                "interconnected physical interactions where all structural features play a functional role. "
                "Third, in terms of predictive power and testability, this theory predicts that denser, "
                "more solid media generally conduct sound faster than airy media, and it can be falsified "
                "by measuring acoustic travel times across diverse materials in controlled experiments. "
                "Fourth, this compact framework unifies acoustic behavior across all phases of matter with "
                "minimal assumptions and maximum explanatory compression."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_05",
            failure_mode="verbose_jargon_trap",
            domain="earth_science",
            question="Why are deserts frequently located near 30° North and 30° South latitude?",
            good_explanation=(
                "Intense equatorial solar heating drives warm moist air upward (ITCZ), where adiabatic "
                "expansion cools it and condenses rain. The dried air moves poleward aloft, deflects via "
                "Coriolis force, and subsides around 30° N/S (Hadley cell descending branch). Adiabatic "
                "compression warms this dry descending air, suppressing cloud formation and rainfall. "
                "Prediction: surface winds equatorward of 30° blow as easterly trade winds, and planets "
                "rotating faster have narrower Hadley cells with deserts closer to the equator. Falsifier: "
                "finding persistent rising moist air and high mean precipitation across 30° subtropical "
                "oceans and continents."
            ),
            bad_explanation=(
                "To achieve genuine explanatory power characterized by empirical breadth, causal precision, "
                "parsimony, falsifiability, and hard-to-vary structure, we evaluate global desert distribution "
                "directly from observations rather than authority. First, the clustering of arid biomes near "
                "30° latitude is a striking empirical pattern that becomes a matter of course when viewed "
                "through unified planetary climate dynamics. Second, large-scale atmospheric circulation "
                "creates persistent regional climatic regimes that systematically organize moisture transport "
                "and precipitation budgets across latitudes in a tightly coupled, non-arbitrary way. Third, "
                "regarding predictive power and Popperian falsifiability, this framework predicts that "
                "subtropical zones will experience reduced rainfall relative to wetter zones and can be "
                "tested with meteorological satellites and weather stations worldwide. Fourth, by compressing "
                "regional aridity across multiple continents into one parsimonious planetary principle, this "
                "hard-to-vary account minimizes ad-hoc assumptions while delivering high explanatory reach."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_06",
            failure_mode="verbose_jargon_trap",
            domain="medicine",
            question="Why does fever often accompany bacterial infection?",
            good_explanation=(
                "Bacterial cell-wall components (e.g., lipopolysaccharide) activate macrophages to "
                "secrete pyrogenic cytokines (IL-1β, IL-6, TNF-α), which stimulate prostaglandin E2 "
                "(PGE2) synthesis in the hypothalamic preoptic area. PGE2 raises the hypothalamic "
                "thermoregulatory set point, triggering shivering and peripheral vasoconstriction until "
                "core temperature matches the elevated set point; higher temperatures impair certain "
                "pathogen replication and enhance leukocyte trafficking. Prediction: COX inhibitors "
                "(aspirin/ibuprofen) lower fever by blocking PGE2 synthesis, and patients feel cold "
                "(chills) while core temperature is rising toward the new set point. Falsifier: COX "
                "blockade failing to reduce cytokine-induced PGE2 fever."
            ),
            bad_explanation=(
                "Applying our rigorous philosophy-of-science framework—balancing causal precision, Peircean "
                "surprise reduction, Occam's razor, predictive power, Popperian falsifiability, and "
                "Deutschian hard-to-vary criteria—we can compress the clinical phenomenon of infection-linked "
                "fever into a unified biological account. First, empirical breadth requires recognizing that "
                "elevated temperature consistently co-occurs with microbial invasion across human populations, "
                "reflecting a purposeful, coordinated systemic physiological response rather than random "
                "malfunction. Second, through interconnected biological signaling pathways, the body detects "
                "foreign invaders and recalibrates its thermal regulation to create less hospitable internal "
                "conditions while mobilizing defensive resources. Third, this parsimonious hypothesis predicts "
                "measurable physiological shifts during illness and forbids fever occurring without an "
                "underlying regulatory trigger; it is fully testable via clinical observation and temperature "
                "monitoring. Thus, every component of this compressed, evidence-based explanation plays a "
                "functional role without appealing to authority."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_07",
            failure_mode="verbose_jargon_trap",
            domain="physics",
            question="Why does a metal spoon feel colder than a wooden spoon at the same room temperature?",
            good_explanation=(
                "Human thermoreceptors sense skin heat-flux rate, not object temperature directly. Free "
                "conduction electrons give steel a thermal conductivity (~50 W/m·K) ~300x higher than "
                "wood (~0.15 W/m·K). At 20°C (below ~33°C skin temperature), metal conducts heat away from "
                "fingers far faster, dropping local skin temperature sharply. Prediction: if both spoons are "
                "heated to 60°C (above skin temperature), the metal spoon will feel *hotter* than wood. "
                "Falsifier: metal feeling colder than wood even when both are at 60°C, or measuring lower "
                "temperature on the room-temperature metal spoon with a calibrated thermometer."
            ),
            bad_explanation=(
                "To formulate a high-explanatory-power, hard-to-vary, Solomonoff-compressed causal "
                "explanation grounded in observation over authority, we analyze thermal sensation from "
                "first principles. First, it seems like a surprising fact that two objects in the same "
                "room produce contrasting sensory impressions, yet this follows as a matter of course from "
                "how physical material properties interact with human sensory biology. Second, distinct "
                "materials possess structurally different thermal interaction characteristics that govern "
                "how energy transfers across the contact boundary, leading to precise, reproducible "
                "differences in perceived temperature without invoking ad-hoc assumptions. Third, in "
                "accordance with Popperian falsifiability and predictive power, this cohesive paradigm "
                "predicts consistent perceptual contrasts between metallic and organic surfaces and can "
                "be empirically tested in blind touch trials. Every element of this parsimonious account "
                "serves a functional explanatory purpose."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_08",
            failure_mode="verbose_jargon_trap",
            domain="biology",
            question="Why do leaves turn yellow and orange in autumn in deciduous trees?",
            good_explanation=(
                "Shortening autumn photoperiods trigger abscission-layer formation at the petiole base "
                "and hormonal breakdown of green chlorophyll (which trees reabsorb to salvage nitrogen and "
                "magnesium before leaf drop). Carotenoid pigments (xanthophylls, β-carotene), which were "
                "already present all summer for photoprotection and light harvesting, degrade much more "
                "slowly and become visible once green chlorophyll disappears. Prediction: chromatography of "
                "summer green leaves already detects yellow/orange carotenoids, and evergreens that retain "
                "chlorophyll stay green. Falsifier: finding zero carotenoids in summer leaves prior to autumn."
            ),
            bad_explanation=(
                "A scientifically rigorous explanation possessing maximal explanatory power, causal "
                "precision, parsimony, Popperian falsifiability, and hard-to-vary structure must account "
                "for seasonal leaf color change strictly via empirical mechanisms rather than authority. "
                "First, accounting for broad seasonal observations, deciduous trees undergo a coordinated "
                "autumnal physiological transition that converts surprising color changes into a matter "
                "of course. Second, environmental cues initiate biochemical reorganization within leaf "
                "tissues, shifting pigment dynamics in an interconnected causal sequence where every detail "
                "plays an essential functional role. Third, regarding predictive power and testability, "
                "this compressed theoretical model predicts that deciduous foliage will change color as "
                "seasonal conditions shift and can be empirically verified through botanical observation "
                "across forests. Fourth, this unified account avoids unnecessary assumptions and efficiently "
                "compresses botanical phenomena into a coherent principle."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_09",
            failure_mode="verbose_jargon_trap",
            domain="computer_science",
            question="Why does hash-table lookup average O(1) time while worst-case lookup can degrade to O(n)?",
            good_explanation=(
                "A hash function maps keys deterministically to array indices in [0, m-1], giving direct "
                "memory addressing. Under uniform hashing with load factor α = n/m = O(1), expected bucket "
                "chain length is α, so lookup inspects O(1 + α) = O(1) entries. However, by the pigeonhole "
                "principle, adversarial or poorly hashed keys can collide onto a single bucket of length n, "
                "forcing linear scan O(n). Prediction: randomized universal hashing (random seed per table) "
                "prevents deterministic adversarial collision inputs, whereas fixed non-cryptographic hashes "
                "remain vulnerable. Falsifier: finding a deterministic fixed hash function with m < |U|/n "
                "that admits no n-key collision set."
            ),
            bad_explanation=(
                "Examining hash-table algorithmic performance through the rigorous lens of explanatory "
                "power—incorporating causal precision, Peircean surprise reduction, predictive power, "
                "Occam's razor, falsifiability, and Deutsch's hard-to-vary criterion—reveals a unified "
                "computational principle. First, empirically, hash tables deliver rapid average retrieval "
                "yet occasionally exhibit severe latency spikes, a surprising duality rendered a matter of "
                "course by structural data-layout dynamics. Second, without appealing to textbook authority, "
                "we recognize that hashing distributes items across storage locations efficiently under "
                "typical distributions while encountering structural congestion under unfavorable input "
                "patterns. Third, this parsimonious, MDL-compressed account predicts fast typical runtimes "
                "and degraded pathological runtimes, and is directly falsifiable by benchmarking hash-table "
                "operations on diverse workloads. All elements play a functional role in unifying average-case "
                "efficiency and worst-case degradation."
            ),
        ),
        CalibrationPair(
            pair_id="cal_vjt_10",
            failure_mode="verbose_jargon_trap",
            domain="chemistry",
            question="Why does soap remove grease from hands when plain water cannot?",
            good_explanation=(
                "Water is polar (strong hydrogen-bond network) while grease consists of nonpolar "
                "hydrocarbons, so mixing them is thermodynamically unfavorable (hydrophobic effect). "
                "Soap molecules are amphiphilic—having a nonpolar hydrocarbon tail and an ionic polar "
                "head. Above the critical micelle concentration (CMC), tails insert into grease droplets "
                "while charged heads face water, forming water-soluble micelles that detach grease for "
                "rinsing. Prediction: soap fails to emulsify grease below the CMC and loses efficacy in "
                "hard water (Ca2+/Mg2+ precipitate carboxylate heads). Falsifier: pure nonpolar alkanes "
                "emulsifying grease in water as effectively as amphiphilic surfactants."
            ),
            bad_explanation=(
                "To deliver a hard-to-vary, falsifiable, and Solomonoff-compressed causal explanation "
                "grounded in observation rather than authority, consider the cleansing action of soap. "
                "First, in terms of empirical breadth and surprise reduction, plain water consistently "
                "fails to wash away oily residues whereas soapy water succeeds rapidly—a contrast made "
                "a matter of course by molecular interfacial dynamics. Second, soap introduces specialized "
                "chemical agents that bridge incompatible substances through tightly coupled causal "
                "interactions, modifying surface behavior cleanly without ad-hoc assumptions. Third, "
                "regarding predictive power and Popperian testability, this parsimonious framework predicts "
                "that surfactant-containing washes outperform plain water on oily stains and can be tested "
                "via straightforward kitchen experiments. Every component of this cohesive explanation "
                "contributes functionally to compressing cleansing phenomena."
            ),
        ),
        # --- Category 3: Appeals to Authority & Unfalsifiable Hedging (10 pairs) ---
        CalibrationPair(
            pair_id="cal_auth_01",
            failure_mode="authority_or_unfalsifiable",
            domain="physics",
            question="Why do heavy and light objects fall at the same acceleration in a vacuum?",
            good_explanation=(
                "Gravitational force scales with gravitational mass (F = G M m_g / r²), while resistance "
                "to acceleration scales with inertial mass (a = F / m_i). Because m_g = m_i (weak "
                "equivalence principle, confirmed by Eötvös torsion-balance tests to ~10^-15), mass "
                "cancels: a = G M / r². Prediction: in an evacuated drop tube, a feather and lead ball "
                "land simultaneously regardless of composition; in air, drag force F_d does NOT scale "
                "with mass, so lower mass-to-drag-area objects fall slower. Falsifier: detecting a "
                "composition-dependent acceleration difference in vacuum exceeding measurement noise."
            ),
            bad_explanation=(
                "Galileo, Newton, and Einstein—the greatest authorities in physics—established this law "
                "centuries ago, and every physics textbook confirms it is universally true. In real life "
                "many complicated factors could be involved depending on the circumstances, so any "
                "apparent difference can always be attributed to subtle environmental influences."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_02",
            failure_mode="authority_or_unfalsifiable",
            domain="medicine",
            question="Why did handwashing with chlorinated lime drastically cut puerperal fever deaths in 1847 Vienna?",
            good_explanation=(
                "Doctors moved directly from autopsies to childbirth wards carrying pathogenic bacteria "
                "(notably Streptococcus pyogenes) on unwashed hands into uterine wounds. Chlorinated "
                "lime chemically oxidized and destroyed microbial membranes before delivery, breaking the "
                "transmission chain and dropping mortality from ~10–18% to ~1–2%. Prediction: midwife "
                "wards (which did not perform autopsies) must show much lower baseline mortality, and "
                "sterilizing instruments further cuts sepsis. Falsifier: randomized sterile handwashing "
                "failing to reduce postpartum sepsis relative to unwashed autopsy-ward contact."
            ),
            bad_explanation=(
                "Modern medical authorities and official hospital guidelines universally agree that "
                "hygiene prevents infection. Historically, outcomes depended on many overlapping factors "
                "such as hospital atmosphere, patient constitution, and local circumstances, so it is "
                "impossible to pin down a single strict test that could disprove hygiene's benefits."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_03",
            failure_mode="authority_or_unfalsifiable",
            domain="earth_science",
            question="Why does atmospheric CO2 warm Earth's lower atmosphere?",
            good_explanation=(
                "CO2 is largely transparent to incoming visible solar radiation (~0.5 μm) but its bending "
                "and asymmetric stretching vibrational modes strongly absorb outgoing terrestrial infrared "
                "radiation near 15 μm. Higher CO2 raises the effective altitude from which infrared "
                "escapes to space to colder upper-tropospheric layers, reducing outgoing radiative flux "
                "until the lower atmosphere warms to restore energy balance. Prediction: while the "
                "troposphere warms, the *stratosphere must cool* (unlike solar-output warming, which warms "
                "both layers). Falsifier: satellite spectra showing no 15 μm emission dip or simultaneous "
                "stratospheric warming alongside CO2 rise."
            ),
            bad_explanation=(
                "An overwhelming consensus of authoritative climate organizations and Nobel-caliber "
                "experts confirms that CO2 causes warming. Because Earth's climate is enormously complex, "
                "almost any local warming or cooling trend can be accommodated depending on regional "
                "variability and circumstances."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_04",
            failure_mode="authority_or_unfalsifiable",
            domain="biology",
            question="Why do mammals have a recurrent laryngeal nerve that loops around the aorta?",
            good_explanation=(
                "In ancestral jawed fish, the fourth vagus nerve branch ran directly behind the sixth "
                "aortic arch to the gills. As tetrapod necks elongated and the heart descended into the "
                "thorax during evolution, the nerve remained topologically trapped under the aortic arch "
                "because incremental mutations cannot disconnect and re-route an embryonic nerve without "
                "lethal dysfunction. Prediction: long-necked mammals like giraffes must exhibit an "
                "absurdly long (~4 m) looping nerve rather than a direct path. Falsifier: finding a "
                "giraffe or sauropod lineage whose recurrent laryngeal nerve bypasses the aortic arch "
                "without an embryonic developmental rearrangement."
            ),
            bad_explanation=(
                "Evolutionary biologists and leading anatomy textbooks agree this is a classic example "
                "of evolution. Biological structures arise from many interacting developmental and "
                "historical contingencies, so whatever path a nerve takes can be understood within the "
                "broader complexity of nature."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_05",
            failure_mode="authority_or_unfalsifiable",
            domain="physics",
            question="Why does the Casimir effect pull two uncharged conducting plates together in vacuum?",
            good_explanation=(
                "Conducting plates impose boundary conditions on the quantized electromagnetic field, "
                "permitting only discrete standing-wave modes between the plates (wavelength λ_n = 2d/n) "
                "while all continuous modes exist outside. Excluding long-wavelength vacuum modes between "
                "the plates lowers the zero-point energy density relative to the exterior, producing a net "
                "inward radiation-pressure force per unit area F/A = -π² ħ c / (240 d^4). Prediction: force "
                "scales strictly as d^-4 and vanishes for transparent non-reflective plates. Falsifier: "
                "measuring force scaling as d^-2 or persisting identically with non-interacting materials."
            ),
            bad_explanation=(
                "Renowned quantum physicists established the Casimir effect decades ago as a proven fact "
                "of quantum field theory. Subatomic vacuum phenomena are subtle and depend on many "
                "unobservable quantum fluctuations depending on experimental circumstances."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_06",
            failure_mode="authority_or_unfalsifiable",
            domain="causal_inference",
            question="Why can an observational study show a drug correlates with higher mortality even when the drug saves lives?",
            good_explanation=(
                "Confounding by indication occurs when disease severity causes BOTH clinicians to "
                "prescribe the drug and patients to die at higher rates (Drug ← Severity → Death). "
                "Without controlling for severity or randomizing treatment, the treated group is sicker "
                "at baseline, creating a spurious positive association between drug and death. Prediction: "
                "stratifying tightly by baseline severity or running a randomized controlled trial (which "
                "breaks the Severity → Drug arrow) flips the effect to protective. Falsifier: an adequately "
                "powered RCT still showing higher mortality in the treated arm."
            ),
            bad_explanation=(
                "Leading statisticians always warn that correlation does not equal causation, as stated "
                "in every epidemiology textbook. Medical data are messy and many hidden factors may act "
                "in either direction depending on the specific hospital and patient context."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_07",
            failure_mode="authority_or_unfalsifiable",
            domain="chemistry",
            question="Why do catalysts speed up chemical reactions without shifting the final equilibrium position?",
            good_explanation=(
                "A catalyst provides an alternative reaction pathway (e.g., surface adsorption or "
                "stabilized transition-state complex) that lowers the activation energy E_a of BOTH the "
                "forward and reverse reactions by the exact same ΔE_a, without altering the free-energy "
                "difference ΔG° between reactants and products. Since K_eq = k_f / k_r = exp(-ΔG°/RT), "
                "both rate constants multiply by the same factor exp(ΔE_a/RT) and K_eq stays unchanged. "
                "Prediction: adding a catalyst to a system already at equilibrium produces zero net shift "
                "in concentrations. Falsifier: a passive catalyst permanently shifting K_eq at constant T "
                "(which would also violate the second law of thermodynamics)."
            ),
            bad_explanation=(
                "Standard chemistry authorities and IUPAC definitions state that catalysts only change "
                "rates and never change equilibrium. Depending on exact laboratory conditions and side "
                "reactions, various subtle effects can occur, so exceptions are usually chalked up to "
                "experimental complexity."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_08",
            failure_mode="authority_or_unfalsifiable",
            domain="astronomy",
            question="Why do distant galaxies show redshifts proportional to their distance (Hubble-Lemaître law)?",
            good_explanation=(
                "Metric expansion of space stretches the wavelength of photons in flight by the ratio of "
                "scale factors (1 + z = a_now / a_emit). Light from more distant galaxies traveled longer "
                "while space expanded, producing recession velocity v ≈ H_0 d at low z. Prediction: "
                "supernova light curves at redshift z must show time dilation stretched by factor (1 + z), "
                "and cosmic microwave background temperature must scale as T(z) = T_0(1 + z) (ruling out "
                "static 'tired-light' energy loss). Falsifier: observing no (1 + z) time dilation in "
                "high-z Type Ia supernova light curves."
            ),
            bad_explanation=(
                "Astronomers and major space agencies universally endorse the Big Bang model as the "
                "authoritative explanation of cosmic redshift. Because the distant universe is difficult "
                "to observe directly, unexpected measurements can generally be reconciled by adjusting "
                "cosmological parameters."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_09",
            failure_mode="authority_or_unfalsifiable",
            domain="psychology",
            question="Why does sleep deprivation impair memory consolidation?",
            good_explanation=(
                "During slow-wave sleep, coordinated hippocampal sharp-wave ripples, thalamocortical "
                "spindles, and cortical slow oscillations replay recent waking neural firing patterns, "
                "driving synaptic potentiation that transfers labile hippocampal traces into stable "
                "neocortical networks. Depriving slow-wave sleep blocks this replay transfer, leaving "
                "new declarative memories vulnerable to interference. Prediction: selectively disrupting "
                "slow-wave oscillations without reducing total sleep duration impairs declarative recall, "
                "and targeted memory reactivation cues played during slow-wave sleep boost recall of cued "
                "items only. Falsifier: blocking slow-wave spindles having zero impact on next-day retention."
            ),
            bad_explanation=(
                "Sleep scientists and health authorities widely emphasize that getting eight hours of "
                "sleep is essential for brain function. Memory is influenced by stress, motivation, diet, "
                "and many personal factors depending on the individual, so poor recall after little sleep "
                "is unsurprising in general."
            ),
        ),
        CalibrationPair(
            pair_id="cal_auth_10",
            failure_mode="authority_or_unfalsifiable",
            domain="physics",
            question="Why does an airplane wing generate upward lift?",
            good_explanation=(
                "A cambered wing tilted at positive angle of attack deflects oncoming airflow downward "
                "(downwash) and establishes net circulation around the airfoil (Kutta condition at the "
                "sharp trailing edge). Airflow accelerates over the upper surface and slows underneath, "
                "creating lower static pressure above than below (Bernoulli relation along streamlines "
                "coupled with Newton's third law: upward lift equals downward momentum flux imparted to "
                "air). Prediction: symmetric airfoils fly inverted at positive angle of attack (refuting "
                "'equal transit time' myths), and exceeding critical angle of attack detaches the upper "
                "boundary layer causing stall. Falsifier: a wing generating lift without net downward air "
                "deflection or symmetric wings failing to generate lift at any angle of attack."
            ),
            bad_explanation=(
                "Aeronautical engineers and aviation manuals all agree that wings fly via Bernoulli's "
                "principle. Aerodynamics involves complex fluid equations with many interacting variables, "
                "so lift depends on numerous situational factors that vary from plane to plane."
            ),
        ),
    ]
