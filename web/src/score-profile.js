// The server's score profile: the default similarity thresholds that suit the
// embedding checkpoint it loaded (GET /client-config -> score_profile).
//
// Checkpoints score on very different scales -- under HOOPS AI 1.2's SIGNAL v3
// two parts of different kinds score around 0.03, under 1.1's v2 around 0.50 --
// so a built-in 0.75 would hide almost every v3 hit. The client therefore
// starts its similarity controls from these values. They are only starting
// points: a value the user sets on screen is used as given.
//
// Until /client-config answers (or when the server is older than this field)
// the legacy numbers below apply: they are the values this client used before
// profiles existed, so an old server behaves exactly as before.

export const LEGACY_SCORE_DEFAULTS = Object.freeze({
  part_search_min: 0.6,
  part_search_default: 0.75,
  assembly_search_min: 0.4,
  assembly_search_default: 0.75,
  assembly_sim_thresh: 0.8,
  catalogue_threshold: 0.95,
  tag_suggest_accept: 0.94,
  tag_suggest_review: 0.92,
});

let profileName = 'legacy';
let defaults = { ...LEGACY_SCORE_DEFAULTS };

// Adopt the profile from /client-config. Fields that are missing or not a
// number in [0, 1] keep their legacy value, so a partial answer cannot leave a
// control without a default.
export function setScoreProfile(profile) {
  const next = { ...LEGACY_SCORE_DEFAULTS };
  const given = profile && typeof profile.defaults === 'object' ? profile.defaults : null;
  if (given) {
    for (const key of Object.keys(next)) {
      const value = Number(given[key]);
      if (given[key] !== null && given[key] !== '' && Number.isFinite(value) && value >= 0 && value <= 1) {
        next[key] = value;
      }
    }
  }
  defaults = next;
  profileName = profile && typeof profile.name === 'string' ? profile.name : 'legacy';
}

export function scoreDefaults() {
  return defaults;
}

export function scoreProfileName() {
  return profileName;
}
