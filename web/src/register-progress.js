// The registration job's progress line and bar, as numbers and text only.
// No DOM and no imports, so tests run it under Node as it ships; register.js
// draws the result.
//
// progress is the job's `progress` object from GET .../jobs/{id}:
//   total / done           files this job submitted / files read so far
//   phase                  'embedding', 'heavy', 'inference' (hoops_ai 1.2),
//                          'retry' for the whole of Pass 2, ...
//   phase_done / phase_total  the SDK bar's own counters: files of the failed
//                          packs in 'heavy', inference batches in 'inference'
//   errors / heavy         counts shown as they are
//
// ctx carries the caller's state across polls:
//   embedBase / embedSpan  the stretch of the bar (percent) the job fills
//   pass1Total             the largest Pass 1 file count seen for this job
//   pass2Inference         Pass 2 has reached inference (latched)
// The returned ctx fields are the values to keep for the next poll.

function clamp01(x) {
  return Math.max(0, Math.min(1, x));
}

export function describeJobProgress(progress, status, ctx = {}) {
  const p = progress || {};
  const terminal = status === 'done' || status === 'failed' || status === 'canceled';
  const embedBase = ctx.embedBase || 0;
  const embedSpan = ctx.embedSpan == null ? 100 : ctx.embedSpan;
  let pass1Total = ctx.pass1Total || 0;
  let pass2Inference = Boolean(ctx.pass2Inference);

  const total = p.total || 0;
  const done = p.done || 0;
  // Until the SDK reports a total the job is still starting up (queued or
  // spinning up its workers): hold the bar at the job's start point and sweep
  // the indeterminate stripe so this stretch does not look frozen.
  const started = total > 0;
  const retrying = p.phase === 'retry';
  const phaseTotal = p.phase_total || 0;
  const phaseDone = p.phase_done || 0;
  // hoops_ai 1.2's "heavy" phase retries the files of failed packs one by
  // one; its bar counts against phase_total (those files), not the job's
  // total. The bar shows the files settled so far -- everything outside the
  // retry set plus the retried ones -- so it does not drop back to done/total.
  const heavy = !retrying && p.phase === 'heavy' && phaseTotal > 0;
  // hoops_ai 1.2 reads every file before it runs inference ('Embedding
  // bodies'), which takes about a third of the run. Its counters are batches,
  // so the bar starts again from the left of the track and follows
  // phase_done / phase_total; with no batch total yet it sweeps instead.
  const inference = !retrying && p.phase === 'inference';
  // Pass 2 stays 'retry' through every stage of the SDK's bar, but outside
  // inference the server sets done and phase_done from the same count, so a
  // difference means the batches of inference are being counted. Inference
  // is the last stage, so once seen it holds for the rest of the job.
  if (retrying && phaseTotal > 0 && phaseDone !== done) pass2Inference = true;

  let fraction = started ? clamp01(done / total) : 0;
  if (started && heavy) fraction = clamp01((total - phaseTotal + done) / total);
  // Max, not assignment: a poll landing between the server's set_total() for
  // Pass 2 and its phase switch would otherwise take the retry count.
  if (started && !retrying) pass1Total = Math.max(pass1Total, total);

  // Pass 2 gets its own stretch at the end of the bar instead of redrawing
  // over Pass 1's: Pass 1 is complete by definition once Pass 2 runs, so it
  // keeps a share weighted by file count (all of Pass 1 against the retry
  // set), and the retry fills the rest by done/total. A job followed only
  // from Pass 2 on never showed its Pass 1 total; it splits the bar in half.
  let pass1End = null;
  let overall = embedBase + fraction * embedSpan;
  if (inference) overall = phaseTotal > 0 ? 100 * clamp01(phaseDone / phaseTotal) : 0;
  if (retrying) {
    const share = pass1Total > 0 && started ? pass1Total / (pass1Total + total) : 0.5;
    pass1End = embedBase + share * embedSpan;
    overall = pass1End + (started ? clamp01(done / total) : 0) * (1 - share) * embedSpan;
  }
  const indeterminate = !terminal && (!started || (inference && phaseTotal <= 0));

  let phaseText = retrying ? `Pass 2: retrying ${total} timed-out file(s)` : `phase: ${p.phase || '-'}`;
  let count = `${done} / ${total}`;
  if (heavy) count = `${done} / ${phaseTotal} (retrying files from failed packs)`;
  if (inference) {
    phaseText = 'all files read';
    count = phaseTotal > 0 ? `Inference: ${phaseDone} / ${phaseTotal} batches` : 'Inference\u2026';
  }
  const bits = [`${status}`, phaseText, count];
  if (retrying && pass2Inference && phaseTotal > 0) bits.push(`inference ${phaseDone} / ${phaseTotal} batches`);
  if (p.errors) bits.push(`${p.errors} error(s)`);
  if (p.heavy) bits.push(`${p.heavy} heavy`);

  return {
    overall,
    pass1End,
    indeterminate,
    text: bits.join('  \u00b7  '),
    pass1Total,
    pass2Inference,
  };
}
