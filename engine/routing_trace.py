"""Deterministic prompt traces for multi-worker routing and prefix-cache experiments."""

MODEL = "smollm2-135m"

_SHARED_PREFIXES = {
    "A": (
        "Harbor Transit Authority quarterly review examines commuter rail reliability "
        "across twelve coastal stations. Average weekday ridership increased four percent "
        "following timetable adjustments that paired express departures with connecting "
        "ferry arrivals. Signal maintainers replaced aging relays along the northern "
        "bridge approaches, cutting intermittent track-circuit faults during morning fog. "
        "Dispatchers reported fewer cascading delays when reserve crews staged near the "
        "central junction rather than at the outer depot. Farebox surveys indicated that "
        "off-peak travelers valued predictable fifteen-minute headways more than marginal "
        "speed gains on short hops. Workshop engineers also completed preventive wheel "
        "inspections ahead of winter frost, lowering unscheduled car removals compared with "
        "the previous quarter. Station platform displays now announce real-time dwell "
        "estimates derived from automatic vehicle location feeds, which reduced doorway "
        "congestion at interchange stairs. Upcoming capital spending focuses on battery "
        "backup cabinets, drainage grading beside low embankments, and LED canopy lighting "
        "to sustain reliable overnight maintenance shifts."
    ),
    "B": (
        "Pacific Kelp Observatory compiled seasonal measurements from moored benthic "
        "sensors spanning shallow rocky reefs and deeper sandy troughs. Cold upwelling "
        "pulses delivered elevated nitrate concentrations throughout spring, supporting "
        "dense canopy growth along exposed headlands while inner coves remained calmer "
        "and warmer. Acoustic tags attached to resident rockfish showed strong daytime "
        "site fidelity near holdfast arches, followed by brief dusk foraging excursions "
        "across adjacent sediment channels. Divers cataloged sea urchin grazing fronts "
        "along two southern transects where kelp recruitment lagged after winter storms "
        "scoured juvenile blades from basalt ledges. Continuous dissolved-oxygen traces "
        "revealed predictable afternoon peaks tied to sunlight penetration and slight "
        "overnight declines near slack tide. Calibration checks against bottle samples "
        "confirmed low instrument drift after quarterly antifouling swaps. Researchers "
        "plan to compare the current dataset with decade-old aerial surveys to evaluate "
        "how marine heatwave duration alters canopy recovery trajectories, understory "
        "shading, and nursery habitat quality for larval invertebrates."
    ),
    "C": (
        "Meridian Seed Cooperative documented germination outcomes across sixteen heirloom "
        "crop trials conducted on clay-loam test beds under variable spring rainfall. "
        "Raised drainage strips reduced waterlogging losses in early pea rows, while "
        "crimson clover cover mulch slowed crust formation across direct-seeded carrot "
        "plots during windy weeks. Soil thermometers logged faster morning warming beneath "
        "dark compost bands, advancing emergence by nearly three days relative to bare "
        "control beds. Field assistants tracked flea-beetle pressure with yellow sticky "
        "cards and rotated brassica seedlings behind lightweight insect netting instead "
        "of applying broad-spectrum sprays. Moisture probes placed twenty centimeters "
        "below the surface guided drip-line scheduling so shallow roots avoided sudden "
        "wilting without leaching soluble nitrogen past the active zone. After harvest, "
        "clean-out crews dried seed lots in ventilated mesh trays until internal humidity "
        "stabilized below safe storage thresholds, recording lot provenance, isolation "
        "distance, and cleaning screen sizes for regional growers."
    ),
    "D": (
        "Cascade Alpine Archive digitized field journals, elevation maps, and glacier "
        "photographs collected between nineteen forty and nineteen eighty-five across "
        "high volcanic ridges. Archivists scanned fragile nitrate negatives at flat-bed "
        "stations using cool illumination before sealing originals inside buffered paper "
        "sleeves stored within climate-controlled vaults. Cartographers georeferenced "
        "historical cairn markers against modern lidar terrain models to align old "
        "sketch transects with contemporary moraine boundaries and stream channels. "
        "Metadata editors standardized place names, observer initials, barometer units, "
        "and approximate snowline dates so researchers can query multi-decade notebooks "
        "without manually flipping brittle index cards. Volunteers transcribed handwritten "
        "weather remarks covering wind direction, rime buildup, and late-summer meltwater "
        "turbidity around headwater basins. Quality audits rechecked a ten-percent random "
        "sample of entries for transcription slips and coordinate swaps, publishing "
        "correction logs alongside downloadable plain-text catalogs intended for watershed "
        "hydrologists and backcountry educators."
    ),
}

_SHARED_ORDER = "AABBCCDD" * 3

_SHARED_QUESTIONS = (
    "In one sentence, summarize the main operational risk.",
    "In one sentence, note which metric improved most.",
    "In one sentence, list one planned next step.",
    "In one sentence, explain why timing matters here.",
    "In one sentence, identify one constraint mentioned.",
    "In one sentence, state the key maintenance finding.",
)

_UNIQUE_TOPICS = (
    ("Acoustic violin makers", "spruce soundboards", "humidity cycling inside workshops", "tap-tone checks before varnishing", "bridge curvature"),
    ("Municipal water utilities", "cast-iron transmission mains", "overnight pressure logging", "lining aging pipe segments", "valve exercising"),
    ("Arctic weather balloons", "radiosonde payloads", "hydrogen filling shelters", "tracking upper-air wind shear", "parachute recovery"),
    ("Independent bookbinders", "linen thread sewing", "grain direction in boards", "pressing glued spines overnight", "acid-free endpapers"),
    ("Tidal mill historians", "sluice gate timbers", "lunar spring tide tables", "measuring millstone dressing wear", "estuary silt removal"),
    ("Geothermal district loops", "insulated steel conduits", "heat-exchanger fouling rates", "balancing return-line temperatures", "wellhead valve seals"),
    ("Suburban apiaries", "langstroth hive inspections", "nectar flow calendar notes", "pollen trap weight sampling", "winter ventilation boards"),
    ("Coastal lighthouse crews", "fresnel lens bearings", "backup diesel generators", "salt-spray gasket replacement", "foghorn timing cams"),
    ("Mountain search teams", "avalanche beacon drills", "ridge-top radio repeaters", "rotating cached battery packs", "snowpack compression tests"),
    ("Botanical glasshouses", "shade cloth actuators", "misting nozzle descaling", "tracking nighttime leaf wetness", "bench drainage trays"),
    ("Ceramic glaze labs", "feldspar batch assays", "kiln thermocouple drift", "logging ramp-and-hold cooling curves", "shrinkage bar calipers"),
    ("Urban tree stewards", "structural soil trenches", "summer trunk watering bags", "pruning clearance near wires", "canopy pest scouting"),
    ("Shortwave radio clubs", "wire dipole tensioning", "solar flux propagation logs", "verifying antenna standing waves", "ferrite choke winding"),
    ("Freshwater mussel surveys", "riffle quadrat sweeps", "dissolved calcium testing", "counting juvenile shell rings", "silt-curtain placement"),
    ("Sourdough bakeries", "starter hydration ratios", "deck-oven steam timing", "flour protein lot comparisons", "bulk fermentation checks"),
    ("Canal lock operators", "paddle gear lubrication", "miter-gate sill clearance", "equalizing basin water levels", "timber fender bolts"),
    ("Wind-tunnel technicians", "pitot rake alignment", "boundary-layer trip strips", "zeroing balance strain gauges", "smoke-wire shutter sync"),
    ("Paper conservationists", "wheat-starch paste mending", "leaf-casting suction tables", "measuring foxing discoloration", "archival box pH tests"),
    ("Solar microgrid engineers", "inverter curtailment logs", "battery thermal envelopes", "sizing feeder breaker trips", "panel soiling washes"),
    ("Estuary oyster farms", "floating mesh cages", "salinity spike alerts", "tumbling shells for shape", "cold-chain harvest crates"),
    ("Observatory dome mechanics", "azimuth ring rollers", "shutter weather-seal rubber", "greasing counterweight cables", "condensation dew heaters"),
    ("Timber bridge inspectors", "increment borer cores", "gusset-plate bolt torque", "logging scour depth profiles", "drain scupper clearing"),
    ("Community theater riggers", "counterweight arbor locks", "hemp rope wear logs", "focusing warm fresnel lamps", "fly-rail cue labeling"),
    ("Desert cistern builders", "limestone plaster coats", "first-flush diverter screens", "measuring evaporation losses", "shaded overflow channels"),
)

_UNIQUE_FRAMES = (
    "Teams documenting {topic} pay close attention to {a} because small shifts alter long-term outcomes. Field records track {b} across changing seasons so technicians catch gradual drift before service interruptions occur. Weekly reviews pair quantitative logs of {c} with short notes describing crew observations, ambient conditions, and replacement parts used. During busy stretches, supervisors prioritize {d} alongside routine calibration so measurements remain comparable across sites and years. Written checklists specify safe tolerances, cleaning intervals, and escalation triggers when readings fall outside expected bands. Rather than replacing entire assemblies early, practitioners compare recent trends against historical baselines to schedule targeted repairs during quiet windows. Training manuals emphasize clear labeling, durable materials, and repeatable inspection steps that newcomers can execute reliably under field constraints. In one sentence, explain why consistent recordkeeping helps {topic}.",
    "Operational notes for {topic} highlight how {a} interacts directly with {b} under daily workload variations. Observers sample {c} at fixed intervals and cross-check anomalies against tool logs before adjusting procedures. Early pilot runs revealed that neglecting {d} led to uneven quality and avoidable rework later in the cycle. To keep budgets predictable, coordinators stagger preventive work across off-peak shifts while holding spare components for critical wear points. Simple visual gauges placed near workbenches help staff recognize threshold changes quickly without interrupting active tasks. After each quarterly audit, leads revise instruction cards to capture lessons learned from minor faults, material substitutions, and supplier delivery delays. This iterative discipline lowers variance across teams and extends the useful lifespan of older equipment without complex automation. In one sentence, name one practical habit described for {topic}.",
    "Case studies covering {topic} examine practical tradeoffs involving {a}, {b}, and realistic maintenance staffing. Planners discovered that monitoring {c} early in each cycle prevents small mismatches from compounding into costly downtime. Crew leads balance thorough checks of {d} against tight turnaround windows by grouping compatible tasks into single visits. Standard worksheets capture ambient readings, batch identifiers, and corrective actions so later analysts can separate environmental effects from process changes. Whenever supplies vary slightly between shipments, technicians run short verification checks before committing full production runs. Clear handoff notes between shifts preserve context around partial adjustments and temporary markers left in place overnight. Over several seasons, disciplined tracking enables modest incremental upgrades that steadily improve reliability, predictability, and material efficiency across participating sites. In one sentence, summarize the main tradeoff faced by {topic}.",
)


def _request(prompt):
    return {
        "model": MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {"num_predict": 8, "temperature": 0},
    }


def trace(kind):
    """Return 24 deterministic Ollama-format requests for ``'shared'`` or ``'unique'``."""
    if kind == "shared":
        seen = dict.fromkeys(_SHARED_PREFIXES, 0)
        items = []
        for label in _SHARED_ORDER:
            idx = seen[label]
            seen[label] = idx + 1
            prompt = f"{_SHARED_PREFIXES[label]} {_SHARED_QUESTIONS[idx]}"
            items.append(_request(prompt))
        return items
    if kind == "unique":
        items = []
        for i, (topic, a, b, c, d) in enumerate(_UNIQUE_TOPICS):
            lead = f"{topic} dossier {i + 1:02d}:"
            body = _UNIQUE_FRAMES[i % len(_UNIQUE_FRAMES)].format(
                topic=topic.lower(), a=a, b=b, c=c, d=d
            )
            items.append(_request(f"{lead} {body}"))
        return items
    raise ValueError(f"unknown trace kind: {kind!r}")
