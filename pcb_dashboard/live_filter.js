"use strict";
/* Camera noise makes a false box flash for a frame or two; a real defect stays in place.
   Average the confidence at one spot over the last `frames` frames, counting 0 where it is missing,
   and confirm it once the average reaches `threshold`. Feed it weak boxes too (LIVE_RAW_CONF):
   steady weak evidence is worth more than a single strong flash. */
const LIVE_RAW_CONF = 0.1;

function createLiveFilter({threshold = 0.25, frames = 8} = {}) {
  let tracks = [], seen = 0;
  const near = (a, b) => Math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) <=
    Math.max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]);
  return {
    update(boxes) {
      seen++;
      for (const track of tracks) track.history.push(null);
      // Strongest first, one per track and frame: two boxes on one defect are not double evidence.
      for (const box of [...boxes].sort((a, b) => b.confidence - a.confidence)) {
        let track = tracks.find((t) => near(t.xyxy, box.xyxy));
        if (!track) tracks.push(track = {history: [null]});
        if (track.history.at(-1)) continue;
        track.history[track.history.length - 1] = box;
        track.xyxy = box.xyxy;
      }
      for (const track of tracks) track.history = track.history.slice(-frames);
      tracks = tracks.filter((t) => t.history.some(Boolean));
      const confirmed = [];
      for (const track of tracks) {
        const votes = {};
        let total = 0;
        for (const box of track.history) if (box) {
          votes[box.class_name] = (votes[box.class_name] || 0) + box.confidence;
          total += box.confidence;
        }
        if (total / frames < threshold) continue;
        confirmed.push({class_name: Object.keys(votes).reduce((a, b) => votes[a] >= votes[b] ? a : b),
                        confidence: total / frames, xyxy: track.xyxy});
      }
      return {confirmed, ready: seen >= frames};
    },
  };
}

if (typeof module !== "undefined") module.exports = {createLiveFilter, LIVE_RAW_CONF};
