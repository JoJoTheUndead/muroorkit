"""Road-sign screening -- legibility, bilingual sizing, guide-sign
placement, variable message signs.

Preliminary / educational estimates, in the spirit of the rest of
MuroorKit: every legibility index, viewer and condition factor,
script width factor, reading rate, decision time, lane-change time
and character limit below is a *stated assumption* to calibrate with
local observation (legibility trials with the actual sign sheeting,
font and driver population, reading-time observation, lane-change
surveys), not a design standard and not an official specification
of any Saudi authority.  Where a governing requirement exists --
letter heights, placement distances, VMS message rules -- it is an
input to pass in or to compare against, not a number asserted here.
No real sign, junction or message is described; all such numbers
are inputs.

Saudi context that motivates the screens: guide signs carry Arabic
and English on one panel, so the panel is governed by whichever
script runs wider and taller, not by the one the designer measured
first; dust, glare and night driving shrink the distance at which
a sign can actually be read below its clean-day value; and a
variable message sign that needs three phases to say something is
asking drivers at highway speed for reading time the legibility
distance does not contain.

How this composes with neighbours: sign sheeting and retroreflective
performance belong with :mod:`muroorkit.standards`, driver perception
and reaction more generally with :mod:`muroorkit.safety`, and
weather-driven message thresholds with
:mod:`muroorkit.weather_ops`; here the questions are the prior
geometric ones -- how far away can this letter height be read, how
big must a bilingual panel be, how far in advance must a guide sign
stand, and can this VMS message be read in the window available.

Units are explicit in argument names.  Letter heights are in
millimetres (how sign shops specify them), distances in metres,
speeds in km/h.  Counts of words, lines and lane changes are whole
numbers (floors for capacity, ceilings for provision, with
float-noise guards so an exact fit is not rounded the wrong way).
Pure standard library.
"""
import math
import unicodedata

__all__ = [
    "LEGIBILITY_CONDITION_FACTOR",
    "VIEWER_FACTOR",
    "SCRIPT_WIDTH_FACTOR",
    "sign_legibility_distance",
    "letter_height_needed",
    "bilingual_sign_size",
    "bilingual_letter_height_for_panel",
    "guide_sign_advance_distance",
    "guide_sign_placement_audit",
    "vms_reading_time",
    "vms_message_capacity",
]

# Stated screening factors multiplying the clean-day legibility
# distance.  Dust and glare are first-order effects on Saudi roads,
# not footnotes, which is why they are named presets rather than a
# single fair-weather number -- but every value is a placeholder for
# a local legibility trial with the actual sheeting and font.
LEGIBILITY_CONDITION_FACTOR = {
    "clear_day": 1.0,
    "night_retroreflective": 0.85,
    "rain": 0.75,
    "glare_or_dust": 0.70,
    "fog_or_heavy_dust": 0.50,
}

# Stated screening factors by viewer group, relative to a younger
# driver with corrected vision.  A sign legible only to the
# reference viewer is legible to a minority of the traffic using it;
# designing to the older-driver factor is the conservative screen.
# Placeholders, not vision standards.
VIEWER_FACTOR = {
    "reference": 1.0,
    "older_driver": 0.75,
    "low_vision": 0.60,
}

# Stated average character advance width as a multiple of letter
# height, for mixed-case English and for connected Arabic script.
# Real fonts vary and Arabic letterforms join, so these are the
# first numbers to replace with the actual typeface metrics; the
# screen's job is to show which script governs the panel.
SCRIPT_WIDTH_FACTOR = {
    "arabic": 0.50,
    "english": 0.62,
}


# ---------------------------------------------------------------- helpers
def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(name, value):
    _require(isinstance(value, (int, float))
             and not isinstance(value, bool) and math.isfinite(value),
             f"{name} must be a finite number")
    return float(value)


def _positive(name, value):
    number = _finite(name, value)
    _require(number > 0, f"{name} must be > 0")
    return number


def _nonnegative(name, value):
    number = _finite(name, value)
    _require(number >= 0, f"{name} must be >= 0")
    return number


def _whole(name, value, minimum=0):
    number = _finite(name, value)
    _require(number == int(number) and number >= minimum,
             f"{name} must be a whole number >= {minimum}")
    return int(number)


def _ceil_exact(exact):
    """Ceiling that does not round an exact fit up on float noise."""
    return math.ceil(exact - 1e-9) if exact > 0 else 0


def _floor_exact(exact):
    """Floor that does not round an exact fit down on float noise."""
    return math.floor(exact + 1e-9) if exact > 0 else 0


def _ceil_to_step(value, step):
    """Round a *needed* quantity up to a step, so feeding it back
    still works."""
    return _ceil_exact(value / step) * step


def _floor_to_step(value, step):
    """Round an *allowable* quantity down to a step, so feeding it
    back still works."""
    return _floor_exact(value / step) * step


def _preset(name, value, table):
    _require(isinstance(value, str) and value in table,
             f"{name} must be one of {tuple(table)}")
    return table[value]


def _legibility_inputs(condition, viewer,
                       legibility_index_m_per_mm):
    condition_factor = _preset("condition", condition,
                               LEGIBILITY_CONDITION_FACTOR)
    viewer_factor = _preset("viewer", viewer, VIEWER_FACTOR)
    index = _positive("legibility_index_m_per_mm",
                      legibility_index_m_per_mm)
    return condition_factor, viewer_factor, index


def _legibility_m(letter_height_mm, condition_factor, viewer_factor,
                  index):
    return (letter_height_mm * index
            * condition_factor * viewer_factor)


# -------------------------------------------------------------- legibility
def sign_legibility_distance(letter_height_mm, speed_kmh=None,
                             required_reading_time_s=None,
                             condition="clear_day",
                             viewer="reference",
                             legibility_index_m_per_mm=0.36):
    """Distance at which a sign's legend first becomes legible.

    The stated model is the classic linear one: legibility distance
    is letter height times a legibility index (default 0.36 m of
    legibility per mm of letter height, i.e. a 300 mm legend reads
    at 108 m -- a placeholder for the actual font, sheeting and
    contrast, to replace with a local trial), scaled by the stated
    condition factor (:data:`LEGIBILITY_CONDITION_FACTOR`: night,
    rain, glare/dust, fog) and viewer factor (:data:`VIEWER_FACTOR`:
    the older-driver screen is the honest one for a public road).

    With ``speed_kmh`` the distance becomes a reading window in
    seconds -- the number that decides whether a legend can be read
    at all, since a sign legible for 108 m gives a driver at
    120 km/h barely three seconds, glances included.  With
    ``required_reading_time_s`` as well, the screen reports the
    distance that reading time needs at that speed and whether the
    letter height provides it, with the margin in metres and
    seconds.  A required reading time without a speed raises: a
    time cannot be tested against a distance without one.
    """
    height = _positive("letter_height_mm", letter_height_mm)
    speed = (None if speed_kmh is None
             else _positive("speed_kmh", speed_kmh))
    required_time = (None if required_reading_time_s is None
                     else _positive("required_reading_time_s",
                                    required_reading_time_s))
    _require(required_time is None or speed is not None,
             "required_reading_time_s needs speed_kmh to test "
             "against a distance")
    condition_factor, viewer_factor, index = _legibility_inputs(
        condition, viewer, legibility_index_m_per_mm)

    distance = _legibility_m(height, condition_factor, viewer_factor,
                             index)
    speed_m_s = speed / 3.6 if speed is not None else None
    window_s = distance / speed_m_s if speed_m_s else None
    needed_m = (speed_m_s * required_time
                if required_time is not None else None)
    fits = (None if needed_m is None
            else bool(distance >= needed_m - 1e-9))
    if fits is None:
        rating = ("legibility_screened" if window_s is None
                  else "reading_window_screened")
    elif fits:
        rating = "adequate_reading_window"
    elif distance >= 0.9 * needed_m:
        rating = "marginal_reading_window"
    else:
        rating = "inadequate_reading_window"
    return {
        "letter_height_mm": height,
        "condition": condition,
        "viewer": viewer,
        "condition_factor": condition_factor,
        "viewer_factor": viewer_factor,
        "legibility_index_m_per_mm": index,
        "legibility_distance_m": round(distance, 2),
        "clear_day_reference_distance_m": round(height * index, 2),
        "speed_kmh": speed,
        "reading_window_s": (round(window_s, 2)
                             if window_s is not None else None),
        "required_reading_time_s": required_time,
        "distance_needed_for_reading_m": (
            round(needed_m, 2) if needed_m is not None else None),
        "margin_m": (round(distance - needed_m, 2)
                     if needed_m is not None else None),
        "margin_s": (round(window_s - required_time, 2)
                     if required_time is not None else None),
        "fits_reading_time": fits,
        "rating": rating,
        "screening_only": True,
    }


def letter_height_needed(required_legibility_distance_m=None,
                         speed_kmh=None, reading_time_s=None,
                         condition="clear_day",
                         viewer="reference",
                         legibility_index_m_per_mm=0.36,
                         round_up_to_mm=5.0,
                         existing_letter_height_mm=None):
    """Inverse legibility screen: letter height a distance requires.

    State the requirement either as a distance
    (``required_legibility_distance_m``) or as a reading task
    (``speed_kmh`` with ``reading_time_s``: the driver needs that
    many seconds of legibility at that speed), or both, in which
    case the larger distance governs -- a sign that must be read
    from a junction 150 m away *and* give four seconds at highway
    speed must satisfy both.  Stating neither, or a speed without a
    reading time, raises rather than inventing a requirement.

    The exact height is rounded *up* to ``round_up_to_mm`` (default
    5 mm, how letter heights are actually specified), so feeding
    ``letter_height_needed_mm`` back into
    :func:`sign_legibility_distance` meets the requirement; one step
    less does not (checked in the tests).  Condition and viewer
    factors work in the direction people forget: designing for the
    older driver in glare does not shave the letter height, it
    roughly doubles it, which is a panel-size and cost conversation
    to have explicitly.  ``existing_letter_height_mm`` turns the
    answer into a shortfall against the sign that is already there.
    """
    required_distance = (
        None if required_legibility_distance_m is None
        else _positive("required_legibility_distance_m",
                       required_legibility_distance_m))
    speed = (None if speed_kmh is None
             else _positive("speed_kmh", speed_kmh))
    reading_time = (None if reading_time_s is None
                    else _positive("reading_time_s", reading_time_s))
    _require((speed is None) == (reading_time is None),
             "speed_kmh and reading_time_s must be stated together")
    _require(required_distance is not None or speed is not None,
             "state required_legibility_distance_m, or speed_kmh "
             "with reading_time_s")
    condition_factor, viewer_factor, index = _legibility_inputs(
        condition, viewer, legibility_index_m_per_mm)
    step = _positive("round_up_to_mm", round_up_to_mm)
    existing = (None if existing_letter_height_mm is None
                else _positive("existing_letter_height_mm",
                               existing_letter_height_mm))

    task_distance = (speed / 3.6 * reading_time
                     if speed is not None else None)
    governing = max(d for d in (required_distance, task_distance)
                    if d is not None)
    exact_height = governing / (index * condition_factor
                                * viewer_factor)
    height_needed = _ceil_to_step(exact_height, step)
    achieved = _legibility_m(height_needed, condition_factor,
                             viewer_factor, index)
    existing_distance = (
        None if existing is None else _legibility_m(
            existing, condition_factor, viewer_factor, index))
    return {
        "required_legibility_distance_m": required_distance,
        "speed_kmh": speed,
        "reading_time_s": reading_time,
        "distance_for_reading_task_m": (
            round(task_distance, 2)
            if task_distance is not None else None),
        "governing_distance_m": round(governing, 2),
        "condition": condition,
        "viewer": viewer,
        "condition_factor": condition_factor,
        "viewer_factor": viewer_factor,
        "legibility_index_m_per_mm": index,
        "exact_letter_height_mm": round(exact_height, 2),
        "letter_height_needed_mm": round(height_needed, 2),
        "round_up_to_mm": step,
        "achieved_legibility_distance_m": round(achieved, 2),
        "existing_letter_height_mm": existing,
        "existing_legibility_distance_m": (
            round(existing_distance, 2)
            if existing_distance is not None else None),
        "existing_meets_requirement": (
            None if existing is None
            else bool(existing_distance >= governing - 1e-9)),
        "letter_height_shortfall_mm": (
            None if existing is None
            else round(max(0.0, height_needed - existing), 2)),
        "screening_only": True,
    }


# ------------------------------------------------------- bilingual sizing
def _effective_characters(name, text):
    """Character count for width estimation.

    Combining marks (Arabic vowel signs and the like) add no advance
    width and count zero; a space counts half a character.  This is
    a stated estimating convention, not typesetting: the real font's
    metrics replace it.
    """
    _require(isinstance(text, str) and text.strip(),
             f"{name} must be a non-empty string")
    _require("\n" not in text and "\t" not in text,
             f"{name} must be a single line (no newline or tab)")
    total = 0.0
    for char in text.strip():
        if unicodedata.combining(char):
            continue
        total += 0.5 if char == " " else 1.0
    return total


def _bilingual_inputs(arabic_text, english_text,
                      arabic_letter_height_ratio,
                      line_height_factor, horizontal_padding_m,
                      vertical_padding_m, line_gap_m):
    arabic_chars = _effective_characters("arabic_text", arabic_text)
    english_chars = _effective_characters("english_text",
                                          english_text)
    ratio = _positive("arabic_letter_height_ratio",
                      arabic_letter_height_ratio)
    line_factor = _positive("line_height_factor", line_height_factor)
    h_padding = _nonnegative("horizontal_padding_m",
                             horizontal_padding_m)
    v_padding = _nonnegative("vertical_padding_m", vertical_padding_m)
    gap = _nonnegative("line_gap_m", line_gap_m)
    return (arabic_chars, english_chars, ratio, line_factor,
            h_padding, v_padding, gap)


def _line_width_m(effective_chars, script, letter_height_mm):
    return (effective_chars * SCRIPT_WIDTH_FACTOR[script]
            * letter_height_mm / 1000.0)


def _panel_height_m(letter_height_mm, ratio, line_factor,
                    v_padding, gap):
    lines_mm = line_factor * letter_height_mm * (1.0 + ratio)
    return 2.0 * v_padding + gap + lines_mm / 1000.0



def _max_height_for_panel(arabic_chars, english_chars, ratio,
                          line_factor, h_padding, v_padding, gap,
                          panel_width, panel_height):
    """Exact largest letter height fitting a panel, and which
    constraint limits it.  Shared by the sizing screen and its
    inverse so neither has to call the other."""
    usable_width = panel_width - 2.0 * h_padding
    usable_height = panel_height - 2.0 * v_padding - gap
    _require(usable_width > 0,
             "horizontal padding alone exhausts panel_width_m")
    _require(usable_height > 0,
             "vertical padding and line gap alone exhaust "
             "panel_height_m")
    limits = {
        "arabic_line_width": (
            usable_width * 1000.0
            / (arabic_chars * SCRIPT_WIDTH_FACTOR["arabic"]
               * ratio)),
        "english_line_width": (
            usable_width * 1000.0
            / (english_chars * SCRIPT_WIDTH_FACTOR["english"])),
        "panel_height": (
            usable_height * 1000.0
            / (line_factor * (1.0 + ratio))),
    }
    limiting = min(limits, key=limits.get)
    return usable_width, usable_height, limits, limiting

def bilingual_sign_size(arabic_text, english_text, letter_height_mm,
                        arabic_letter_height_ratio=1.15,
                        line_height_factor=1.35,
                        horizontal_padding_m=0.20,
                        vertical_padding_m=0.15,
                        line_gap_m=0.10,
                        max_panel_width_m=None,
                        max_panel_height_m=None):
    """Panel size a bilingual (Arabic + English) legend requires.

    ``letter_height_mm`` is the English letter height; the Arabic
    line is set larger by ``arabic_letter_height_ratio`` (default
    1.15, stated assumption: Arabic letterforms need more height
    than Latin capitals for comparable legibility, so equal nominal
    heights do not give equal reading distances -- calibrate with
    the actual typefaces).  Each line's width is its effective
    character count (combining marks free, spaces half) times the
    stated script width factor (:data:`SCRIPT_WIDTH_FACTOR`) times
    its letter height.  The panel width is the wider line plus
    padding both sides; the panel height is both lines at
    ``line_height_factor`` times their letter heights, plus the
    inter-line gap and vertical padding.

    ``governing_script`` names the line that sets the width -- the
    usual bilingual-sign surprise is that it is not always the same
    script: a short Arabic place name over a long English
    transliteration is governed by English, and shrinking the Arabic
    line would not narrow that panel at all.  With
    ``max_panel_width_m`` / ``max_panel_height_m`` (a gantry, a
    wall, an existing panel) the screen reports fit, overflow and
    utilisation per dimension, and the largest letter height that
    would fit, via :func:`bilingual_letter_height_for_panel`.
    """
    height = _positive("letter_height_mm", letter_height_mm)
    (arabic_chars, english_chars, ratio, line_factor,
     h_padding, v_padding, gap) = _bilingual_inputs(
        arabic_text, english_text, arabic_letter_height_ratio,
        line_height_factor, horizontal_padding_m,
        vertical_padding_m, line_gap_m)
    max_width = (None if max_panel_width_m is None
                 else _positive("max_panel_width_m",
                                max_panel_width_m))
    max_height = (None if max_panel_height_m is None
                  else _positive("max_panel_height_m",
                                 max_panel_height_m))

    arabic_height = height * ratio
    arabic_width = _line_width_m(arabic_chars, "arabic",
                                 arabic_height)
    english_width = _line_width_m(english_chars, "english", height)
    governing = ("arabic" if arabic_width > english_width + 1e-9
                 else "english" if english_width > arabic_width + 1e-9
                 else "tie")
    panel_width = max(arabic_width, english_width) + 2.0 * h_padding
    panel_height = _panel_height_m(height, ratio, line_factor,
                                   v_padding, gap)
    fits_width = (None if max_width is None
                  else bool(panel_width <= max_width + 1e-9))
    fits_height = (None if max_height is None
                   else bool(panel_height <= max_height + 1e-9))
    fits = (None if fits_width is None and fits_height is None
            else bool(fits_width is not False
                      and fits_height is not False))
    # Largest height fitting the stated maxima, for the redesign
    # conversation when this size does not fit.  A maximum that the
    # padding alone exhausts has no such height.
    max_fitting = None
    if max_width is not None or max_height is not None:
        try:
            _, _, limits, limiting = _max_height_for_panel(
                arabic_chars, english_chars, ratio, line_factor,
                h_padding, v_padding, gap,
                max_width if max_width is not None else panel_width,
                max_height if max_height is not None
                else panel_height)
            floored = _floor_to_step(limits[limiting], 1.0)
            max_fitting = floored if floored >= 1.0 else None
        except ValueError:
            max_fitting = None
    rating = ("panel_sized" if fits is None else
              "fits_panel" if fits else "exceeds_panel")
    return {
        "arabic_text": arabic_text.strip(),
        "english_text": english_text.strip(),
        "letter_height_mm": height,
        "arabic_letter_height_mm": round(arabic_height, 2),
        "arabic_letter_height_ratio": ratio,
        "arabic_effective_characters": arabic_chars,
        "english_effective_characters": english_chars,
        "arabic_line_width_m": round(arabic_width, 3),
        "english_line_width_m": round(english_width, 3),
        "governing_script": governing,
        "panel_width_m": round(panel_width, 3),
        "panel_height_m": round(panel_height, 3),
        "panel_area_m2": round(panel_width * panel_height, 3),
        "aspect_ratio_width_to_height": round(
            panel_width / panel_height, 3),
        "max_panel_width_m": max_width,
        "max_panel_height_m": max_height,
        "fits_width": fits_width,
        "fits_height": fits_height,
        "fits_panel": fits,
        "width_overflow_m": (
            None if max_width is None
            else round(max(0.0, panel_width - max_width), 3)),
        "height_overflow_m": (
            None if max_height is None
            else round(max(0.0, panel_height - max_height), 3)),
        "width_utilization": (
            None if max_width is None
            else round(panel_width / max_width, 4)),
        "height_utilization": (
            None if max_height is None
            else round(panel_height / max_height, 4)),
        "max_letter_height_that_fits_mm": max_fitting,
        "rating": rating,
        "screening_only": True,
    }


def bilingual_letter_height_for_panel(arabic_text, english_text,
                                      panel_width_m, panel_height_m,
                                      arabic_letter_height_ratio=1.15,
                                      line_height_factor=1.35,
                                      horizontal_padding_m=0.20,
                                      vertical_padding_m=0.15,
                                      line_gap_m=0.10,
                                      min_letter_height_mm=None):
    """Inverse bilingual screen: largest legend a fixed panel holds.

    Solves :func:`bilingual_sign_size` three ways -- the height the
    Arabic line width allows, the height the English line width
    allows, and the height the panel height allows for both lines
    together -- and takes the smallest, rounded *down* to a whole
    millimetre so feeding it back into the sizing screen fits the
    panel (checked in the tests).  ``limiting_dimension`` names
    which constraint governs: widening a panel whose height limits
    buys no legibility at all, which is the expensive mistake this
    screen exists to prevent.

    Padding that alone exhausts the panel raises: there is no legend
    height, however small, that fits a panel narrower than its own
    margins.  With ``min_letter_height_mm`` (from
    :func:`letter_height_needed` for the approach speed) the screen
    answers the real question -- can this panel carry a legend
    legible in time -- and a panel that cannot needs a bigger panel
    or a shorter legend, not smaller letters.
    """
    panel_width = _positive("panel_width_m", panel_width_m)
    panel_height = _positive("panel_height_m", panel_height_m)
    (arabic_chars, english_chars, ratio, line_factor,
     h_padding, v_padding, gap) = _bilingual_inputs(
        arabic_text, english_text, arabic_letter_height_ratio,
        line_height_factor, horizontal_padding_m,
        vertical_padding_m, line_gap_m)
    min_height = (None if min_letter_height_mm is None
                  else _positive("min_letter_height_mm",
                                 min_letter_height_mm))
    usable_width, usable_height, limits, limiting = \
        _max_height_for_panel(
            arabic_chars, english_chars, ratio, line_factor,
            h_padding, v_padding, gap, panel_width, panel_height)
    by_arabic = limits["arabic_line_width"]
    by_english = limits["english_line_width"]
    by_height = limits["panel_height"]
    exact = limits[limiting]
    max_height = _floor_to_step(exact, 1.0)
    _require(max_height >= 1.0,
             "panel holds no whole-millimetre letter height")
    width_used = (max(
        _line_width_m(arabic_chars, "arabic", max_height * ratio),
        _line_width_m(english_chars, "english", max_height))
        + 2.0 * h_padding)
    height_used = _panel_height_m(max_height, ratio, line_factor,
                                  v_padding, gap)
    meets_minimum = (None if min_height is None
                     else bool(max_height >= min_height - 1e-9))
    rating = ("panel_capacity_screened" if meets_minimum is None
              else "panel_carries_legible_legend" if meets_minimum
              else "panel_too_small_for_legible_legend")
    return {
        "arabic_text": arabic_text.strip(),
        "english_text": english_text.strip(),
        "panel_width_m": panel_width,
        "panel_height_m": panel_height,
        "usable_width_m": round(usable_width, 3),
        "usable_height_m": round(usable_height, 3),
        "max_height_by_arabic_width_mm": round(by_arabic, 2),
        "max_height_by_english_width_mm": round(by_english, 2),
        "max_height_by_panel_height_mm": round(by_height, 2),
        "limiting_dimension": limiting,
        "exact_max_letter_height_mm": round(exact, 2),
        "max_letter_height_mm": max_height,
        "arabic_letter_height_at_max_mm": round(max_height * ratio,
                                                2),
        "panel_width_used_at_max_m": round(width_used, 3),
        "panel_height_used_at_max_m": round(height_used, 3),
        "min_letter_height_mm": min_height,
        "meets_min_letter_height": meets_minimum,
        "letter_height_shortfall_mm": (
            None if min_height is None
            else round(max(0.0, min_height - max_height), 2)),
        "rating": rating,
        "screening_only": True,
    }


# ------------------------------------------------- guide sign placement
def _advance_inputs(speed_kmh, lane_changes_needed, reading_time_s,
                    decision_time_s, lane_change_time_s,
                    exit_speed_kmh, deceleration_m_s2):
    speed = _positive("speed_kmh", speed_kmh)
    lane_changes = _whole("lane_changes_needed", lane_changes_needed)
    reading = _positive("reading_time_s", reading_time_s)
    decision = _nonnegative("decision_time_s", decision_time_s)
    lane_change = _positive("lane_change_time_s", lane_change_time_s)
    exit_speed = (None if exit_speed_kmh is None
                  else _nonnegative("exit_speed_kmh", exit_speed_kmh))
    deceleration = _positive("deceleration_m_s2", deceleration_m_s2)
    return (speed, lane_changes, reading, decision, lane_change,
            exit_speed, deceleration)


def _advance_components(speed, lane_changes, reading, decision,
                        lane_change, exit_speed, deceleration):
    speed_m_s = speed / 3.6
    reading_decision_m = speed_m_s * (reading + decision)
    manoeuvre_m = speed_m_s * lane_change * lane_changes
    if exit_speed is None or exit_speed >= speed:
        braking_m = 0.0
    else:
        braking_m = ((speed_m_s ** 2 - (exit_speed / 3.6) ** 2)
                     / (2.0 * deceleration))
    return reading_decision_m, manoeuvre_m, braking_m


def guide_sign_advance_distance(speed_kmh, lane_changes_needed=0,
                                reading_time_s=3.0,
                                decision_time_s=2.0,
                                lane_change_time_s=3.5,
                                exit_speed_kmh=None,
                                deceleration_m_s2=2.5,
                                round_up_to_m=10.0):
    """How far before a decision point a guide sign must stand.

    The stated model adds the distances a driver covers while doing
    each part of the task, at approach speed: reading the legend
    (default 3 s -- longer for a bilingual legend with several
    destinations; state it), deciding (default 2 s), and changing
    lanes (default 3.5 s per lane change, including gap search in
    traffic -- the figure a free-flow assumption understates most),
    plus braking distance from approach speed to ``exit_speed_kmh``
    at a comfortable ``deceleration_m_s2`` (default 2.5) when the
    manoeuvre ends slower than it starts, as at an exit ramp.  The
    components are added as if sequential, which is conservative --
    in reality braking overlaps the last lane change -- and stated
    as such, because the alternative error (a sign readable only
    after the last safe lane-change point) is the one that produces
    late swerves across gore areas.

    ``recommended_advance_distance_m`` rounds the total up to
    ``round_up_to_m`` (default 10 m, how placement is set out).
    Note what dominates at highway speed: at 120 km/h each lane
    change alone is over 115 m, so a three-lane weave to an exit
    needs its advance sign the better part of a kilometre out --
    or, better, lane-use signing that starts the sorting earlier.
    An exit speed at or above approach speed adds no braking
    distance; it does not subtract any.
    """
    (speed, lane_changes, reading, decision, lane_change,
     exit_speed, deceleration) = _advance_inputs(
        speed_kmh, lane_changes_needed, reading_time_s,
        decision_time_s, lane_change_time_s, exit_speed_kmh,
        deceleration_m_s2)
    step = _positive("round_up_to_m", round_up_to_m)
    reading_decision_m, manoeuvre_m, braking_m = _advance_components(
        speed, lane_changes, reading, decision, lane_change,
        exit_speed, deceleration)
    total = reading_decision_m + manoeuvre_m + braking_m
    recommended = _ceil_to_step(total, step)
    return {
        "speed_kmh": speed,
        "lane_changes_needed": lane_changes,
        "reading_time_s": reading,
        "decision_time_s": decision,
        "lane_change_time_s": lane_change,
        "exit_speed_kmh": exit_speed,
        "deceleration_m_s2": deceleration,
        "reading_and_decision_distance_m": round(
            reading_decision_m, 2),
        "manoeuvre_distance_m": round(manoeuvre_m, 2),
        "braking_distance_m": round(braking_m, 2),
        "total_advance_distance_m": round(total, 2),
        "recommended_advance_distance_m": recommended,
        "round_up_to_m": step,
        "equivalent_time_at_speed_s": round(total / (speed / 3.6),
                                            2),
        "distance_per_lane_change_m": round(
            speed / 3.6 * lane_change, 2),
        "screening_only": True,
    }


def guide_sign_placement_audit(existing_advance_distance_m,
                               speed_kmh, lane_changes_needed=0,
                               reading_time_s=3.0,
                               decision_time_s=2.0,
                               lane_change_time_s=3.5,
                               exit_speed_kmh=None,
                               deceleration_m_s2=2.5):
    """Audit an existing guide sign's advance distance.

    Compares where the sign actually stands (distance before the
    decision point -- the gore, the junction, the lane drop, not
    the start of the taper) against
    :func:`guide_sign_advance_distance` for the same task.  Bands:
    ``adequate`` at or beyond the required distance, ``marginal``
    within 10 % short of it (a repeat sign or earlier lane-use
    signing may close that gap), ``inadequate`` beyond -- the
    geometry that produces late lane changes, and no amount of
    letter height fixes a sign that is simply too close.

    ``max_lane_changes_that_fit`` inverts the screen: how many whole
    lane changes the existing distance actually affords after
    reading, decision and braking.  When even zero lane changes do
    not fit (``fits_without_lane_change`` false), the sign is too
    close for its own legend to be read and acted on, before any
    weaving is considered.  ``max_speed_for_existing_distance`` is
    deliberately not reported: with braking in the model it needs
    solving a quadratic whose answer would dress a screening model
    up as precision; the margin and shortfall are the honest
    outputs.
    """
    existing = _positive("existing_advance_distance_m",
                         existing_advance_distance_m)
    (speed, lane_changes, reading, decision, lane_change,
     exit_speed, deceleration) = _advance_inputs(
        speed_kmh, lane_changes_needed, reading_time_s,
        decision_time_s, lane_change_time_s, exit_speed_kmh,
        deceleration_m_s2)
    reading_decision_m, manoeuvre_m, braking_m = _advance_components(
        speed, lane_changes, reading, decision, lane_change,
        exit_speed, deceleration)
    required = reading_decision_m + manoeuvre_m + braking_m
    fixed_m = reading_decision_m + braking_m
    per_lane_change_m = speed / 3.6 * lane_change
    max_lane_changes = _floor_exact(
        (existing - fixed_m) / per_lane_change_m)
    margin = existing - required
    rating = ("adequate" if margin >= -1e-9 else
              "marginal" if existing >= 0.9 * required
              else "inadequate")
    return {
        "existing_advance_distance_m": existing,
        "speed_kmh": speed,
        "lane_changes_needed": lane_changes,
        "required_advance_distance_m": round(required, 2),
        "reading_and_decision_distance_m": round(
            reading_decision_m, 2),
        "manoeuvre_distance_m": round(manoeuvre_m, 2),
        "braking_distance_m": round(braking_m, 2),
        "margin_m": round(margin, 2),
        "shortfall_m": round(max(0.0, -margin), 2),
        "existing_to_required_ratio": round(existing / required, 4),
        "fits_without_lane_change": bool(existing >= fixed_m - 1e-9),
        "max_lane_changes_that_fit": max_lane_changes,
        "rating": rating,
        "screening_only": True,
    }


# ------------------------------------------------------------ VMS reading
def _vms_phases(message):
    if isinstance(message, str):
        phases = [message]
    elif isinstance(message, (list, tuple)):
        phases = list(message)
    else:
        raise ValueError(
            "message must be a string or a list/tuple of phase "
            "strings")
    _require(phases, "message must contain at least one phase")
    cleaned = []
    for phase in phases:
        _require(isinstance(phase, str) and phase.strip(),
                 "each VMS phase must be a non-empty string")
        cleaned.append(phase.strip("\n").strip())
    return cleaned


def _vms_counts(phases):
    words_per_phase = [len(phase.split()) for phase in phases]
    lines = [phase.split("\n") for phase in phases]
    return {
        "words_per_phase": words_per_phase,
        "words": sum(words_per_phase),
        "lines_per_phase": [len(phase_lines)
                            for phase_lines in lines],
        "max_line_characters": max(
            len(line.strip()) for phase_lines in lines
            for line in phase_lines),
        "characters_excluding_whitespace": sum(
            len("".join(phase.split())) for phase in phases),
    }


def _vms_reading_seconds(words, phase_count, base_orientation_s,
                         reading_rate_words_per_s,
                         phase_transition_penalty_s):
    return (base_orientation_s
            + words / reading_rate_words_per_s
            + (phase_count - 1) * phase_transition_penalty_s)


def _vms_window(speed_kmh, legibility_distance_m, letter_height_mm,
                condition, viewer, legibility_index_m_per_mm,
                finish_before_sign_distance_m):
    """Usable reading window: legibility distance (stated, derived
    from letter height, or the smaller of both) less the distance
    by which reading must finish before the sign."""
    speed = (None if speed_kmh is None
             else _positive("speed_kmh", speed_kmh))
    stated = (None if legibility_distance_m is None
              else _positive("legibility_distance_m",
                             legibility_distance_m))
    height = (None if letter_height_mm is None
              else _positive("letter_height_mm", letter_height_mm))
    condition_factor, viewer_factor, index = _legibility_inputs(
        condition, viewer, legibility_index_m_per_mm)
    finish_before = _nonnegative("finish_before_sign_distance_m",
                                 finish_before_sign_distance_m)
    derived = (None if height is None else _legibility_m(
        height, condition_factor, viewer_factor, index))
    candidates = [d for d in (stated, derived) if d is not None]
    legibility = min(candidates) if candidates else None
    _require(legibility is None or finish_before < legibility,
             "finish_before_sign_distance_m must be less than the "
             "legibility distance")
    usable = (None if legibility is None
              else legibility - finish_before)
    available_s = (None if usable is None or speed is None
                   else usable / (speed / 3.6))
    return speed, stated, derived, legibility, finish_before, \
        usable, available_s


def vms_reading_time(message, speed_kmh=None,
                     legibility_distance_m=None,
                     letter_height_mm=None,
                     condition="clear_day", viewer="reference",
                     legibility_index_m_per_mm=0.36,
                     finish_before_sign_distance_m=0.0,
                     base_orientation_s=1.0,
                     reading_rate_words_per_s=2.0,
                     phase_transition_penalty_s=0.5,
                     phase_dwell_s=None,
                     max_characters_per_line=20,
                     max_lines_per_phase=3):
    """Can a variable-message-sign message be read in time?

    ``message`` is one phase as a string (newlines separate lines)
    or a list/tuple of phase strings.  The stated reading model is
    a base orientation time (default 1 s to notice and start) plus
    words at ``reading_rate_words_per_s`` (default 2 words/s while
    driving -- glances away from the road, not desk reading) plus a
    transition penalty per extra phase (default 0.5 s; a driver who
    arrives mid-cycle also waits, which this screen does not add,
    so multi-phase messages are flattered, not penalised).  Word
    count is the honest currency: abbreviations drivers must decode
    cost more than words, which is a message-design review, not
    something a counter can see.

    The window it must fit is the legibility distance -- stated, or
    derived from ``letter_height_mm`` via
    :func:`sign_legibility_distance` under the stated condition and
    viewer, or the smaller of the two when both are given -- less
    ``finish_before_sign_distance_m`` (reading that finishes at the
    sign face finishes too late to act on), divided by approach
    speed.  ``required_legibility_distance_m`` inverts that: the
    legibility the message needs at that speed.

    Density is screened separately from time: lines longer than
    ``max_characters_per_line`` (default 20) or phases taller than
    ``max_lines_per_phase`` (default 3) are flagged in ``warnings``
    and cap the rating at ``message_too_dense`` however much time
    there is, because a wall of text is not read faster by being
    visible longer.  With ``phase_dwell_s``, each phase must also
    stay up long enough to be read:
    ``min_phase_dwell_needed_s`` is the longest phase's word time
    plus the transition penalty, and a shorter dwell is flagged --
    phases that change mid-read are how half a message gets acted
    on.
    """
    phases = _vms_phases(message)
    counts = _vms_counts(phases)
    base = _nonnegative("base_orientation_s", base_orientation_s)
    rate = _positive("reading_rate_words_per_s",
                     reading_rate_words_per_s)
    penalty = _nonnegative("phase_transition_penalty_s",
                           phase_transition_penalty_s)
    dwell = (None if phase_dwell_s is None
             else _positive("phase_dwell_s", phase_dwell_s))
    max_chars = _whole("max_characters_per_line",
                       max_characters_per_line, minimum=1)
    max_lines = _whole("max_lines_per_phase", max_lines_per_phase,
                       minimum=1)
    (speed, stated, derived, legibility, finish_before, usable,
     available_s) = _vms_window(
        speed_kmh, legibility_distance_m, letter_height_mm,
        condition, viewer, legibility_index_m_per_mm,
        finish_before_sign_distance_m)

    reading_s = _vms_reading_seconds(counts["words"], len(phases),
                                     base, rate, penalty)
    warnings = []
    if counts["max_line_characters"] > max_chars:
        warnings.append("line_exceeds_character_limit")
    if max(counts["lines_per_phase"]) > max_lines:
        warnings.append("phase_exceeds_line_limit")
    min_dwell = (max(counts["words_per_phase"]) / rate
                 + (penalty if len(phases) > 1 else 0.0))
    dwell_ok = None if dwell is None else bool(dwell >= min_dwell
                                               - 1e-9)
    if dwell_ok is False:
        warnings.append("phase_dwell_too_short")
    fits = (None if available_s is None
            else bool(reading_s <= available_s + 1e-9))
    required_legibility = (
        None if speed is None
        else speed / 3.6 * reading_s + finish_before)
    if warnings and ("line_exceeds_character_limit" in warnings
                     or "phase_exceeds_line_limit" in warnings):
        rating = "message_too_dense"
    elif fits is None:
        rating = "reading_time_screened"
    elif fits and dwell_ok is not False:
        rating = "readable_in_window"
    elif fits:
        rating = "fits_window_but_phase_dwell_too_short"
    elif reading_s <= 1.1 * available_s:
        rating = "marginal_in_window"
    else:
        rating = "not_readable_in_window"
    return {
        "phases": len(phases),
        "words": counts["words"],
        "words_per_phase": counts["words_per_phase"],
        "lines_per_phase": counts["lines_per_phase"],
        "max_line_characters": counts["max_line_characters"],
        "characters_excluding_whitespace":
            counts["characters_excluding_whitespace"],
        "base_orientation_s": base,
        "reading_rate_words_per_s": rate,
        "reading_time_s": round(reading_s, 2),
        "phase_dwell_s": dwell,
        "min_phase_dwell_needed_s": round(min_dwell, 2),
        "phase_dwell_is_enough": dwell_ok,
        "display_cycle_s": (None if dwell is None
                            else round(dwell * len(phases), 2)),
        "speed_kmh": speed,
        "legibility_distance_m": (round(legibility, 2)
                                  if legibility is not None
                                  else None),
        "usable_reading_distance_m": (round(usable, 2)
                                      if usable is not None
                                      else None),
        "available_reading_time_s": (round(available_s, 2)
                                     if available_s is not None
                                     else None),
        "required_legibility_distance_m": (
            round(required_legibility, 2)
            if required_legibility is not None else None),
        "reading_time_utilization": (
            None if available_s is None
            else round(reading_s / available_s, 4)),
        "fits_window": fits,
        "warnings": warnings,
        "rating": rating,
        "screening_only": True,
    }


def vms_message_capacity(speed_kmh, legibility_distance_m=None,
                         letter_height_mm=None,
                         condition="clear_day", viewer="reference",
                         legibility_index_m_per_mm=0.36,
                         finish_before_sign_distance_m=0.0,
                         phases=1,
                         base_orientation_s=1.0,
                         reading_rate_words_per_s=2.0,
                         phase_transition_penalty_s=0.5,
                         max_characters_per_line=20,
                         max_lines_per_phase=3,
                         average_characters_per_word=5.0,
                         target_words=None):
    """Inverse VMS screen: how much message the window holds.

    Inverts :func:`vms_reading_time` at a stated approach speed and
    legibility distance (stated, derived from letter height, or the
    smaller of both; one of them must be given, since capacity
    without a window is meaningless).  ``max_words`` is the whole
    words whose reading time -- base orientation, word rate,
    phase-transition penalties -- fits the usable window; feeding a
    message of exactly that many words back into the reading screen
    fits, and one word more does not (checked in the tests).  When
    the window does not even cover the base orientation time,
    ``max_words`` is zero and ``feasible`` is false: the sign is too
    small, too late or too fast for any message, and shortening the
    text cannot fix it.

    Character capacity is screened alongside: lines times phases
    times ``max_characters_per_line``, converted to words at
    ``average_characters_per_word`` plus a space, because a message
    can fit the clock and still not fit the sign face.
    ``governing_limit`` names whichever binds.  With
    ``target_words`` the screen also reports the legibility distance
    and letter height that message would need at this speed -- the
    specification to take to the sign supplier, instead of trimming
    a safety message to fit an undersized sign.
    """
    phase_count = _whole("phases", phases, minimum=1)
    base = _nonnegative("base_orientation_s", base_orientation_s)
    rate = _positive("reading_rate_words_per_s",
                     reading_rate_words_per_s)
    penalty = _nonnegative("phase_transition_penalty_s",
                           phase_transition_penalty_s)
    max_chars = _whole("max_characters_per_line",
                       max_characters_per_line, minimum=1)
    max_lines = _whole("max_lines_per_phase", max_lines_per_phase,
                       minimum=1)
    avg_word = _positive("average_characters_per_word",
                         average_characters_per_word)
    target = (None if target_words is None
              else _whole("target_words", target_words, minimum=1))
    (speed, stated, derived, legibility, finish_before, usable,
     available_s) = _vms_window(
        speed_kmh, legibility_distance_m, letter_height_mm,
        condition, viewer, legibility_index_m_per_mm,
        finish_before_sign_distance_m)
    _require(speed is not None, "speed_kmh is required")
    _require(legibility is not None,
             "state legibility_distance_m or letter_height_mm")

    overhead_s = base + (phase_count - 1) * penalty
    word_budget_s = available_s - overhead_s
    max_words_by_time = _floor_exact(word_budget_s * rate)
    character_capacity = max_chars * max_lines * phase_count
    max_words_by_face = _floor_exact(
        (character_capacity + 1) / (avg_word + 1.0))
    max_words = min(max_words_by_time, max_words_by_face)
    governing = ("reading_time" if max_words_by_time
                 < max_words_by_face else
                 "sign_face" if max_words_by_face
                 < max_words_by_time else "tie")
    feasible = bool(max_words >= 1)
    if target is None:
        target_time = target_legibility = target_height = None
        target_fits = None
    else:
        target_time = _vms_reading_seconds(target, phase_count, base,
                                           rate, penalty)
        target_legibility = speed / 3.6 * target_time + finish_before
        target_height = letter_height_needed(
            required_legibility_distance_m=target_legibility,
            condition=condition, viewer=viewer,
            legibility_index_m_per_mm=legibility_index_m_per_mm,
        )["letter_height_needed_mm"]
        target_fits = bool(target <= max_words)
    rating = ("no_message_fits_window" if not feasible else
              "capacity_screened" if target is None else
              "target_message_fits" if target_fits
              else "target_message_too_long")
    return {
        "speed_kmh": speed,
        "legibility_distance_m": round(legibility, 2),
        "usable_reading_distance_m": round(usable, 2),
        "available_reading_time_s": round(available_s, 2),
        "phases": phase_count,
        "overhead_s": round(overhead_s, 2),
        "max_words_by_reading_time": max_words_by_time,
        "character_capacity": character_capacity,
        "max_words_by_sign_face": max_words_by_face,
        "max_words": max_words,
        "governing_limit": governing,
        "feasible": feasible,
        "target_words": target,
        "target_reading_time_s": (round(target_time, 2)
                                  if target_time is not None
                                  else None),
        "target_required_legibility_distance_m": (
            round(target_legibility, 2)
            if target_legibility is not None else None),
        "target_letter_height_needed_mm": target_height,
        "target_fits": target_fits,
        "rating": rating,
        "screening_only": True,
    }
