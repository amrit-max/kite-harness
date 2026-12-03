"use strict";

const runs = document.querySelector("#runs");
const memory = document.querySelector("#memory");
const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });

function formatScore(score) {
  return `${score.passed}/${score.total} · ${percent.format(score.rate)}`;
}

function renderRun(run) {
  const details = element("details", "record");
  const summary = element("summary", "run-summary");
  const title = element("div", "run-title");
  title.append(element("strong", "", run.setting === "fixed" ? "Fixed" : "Legacy"));
  title.append(element("span", "meta", `${run.suite} · ${run.id.slice(0, 8)}`));
  const scores = element("div", "run-scores");
  for (const [split, data] of Object.entries(run.sets)) {
    const part = element("div", "mini-score");
    part.append(element("span", "meta", split), element("strong", "", formatScore(data.overall)));
    scores.append(part);
    const table = element("table");
    table.append(element("caption", "", split));
    const header = table.createTHead().insertRow();
    header.append(element("th", "", "Task"), element("th", "", "Pass rate"));
    const body = table.createTBody();
    for (const [task, score] of Object.entries(data.tasks)) {
      const row = body.insertRow();
      row.append(element("td", "task-id", task), element("td", "", formatScore(score)));
    }
    details.append(table);
  }
  if (run.errors) details.append(element("p", "meta", `${run.errors} trial(s) ended with an execution error.`));
  summary.append(title, scores);
  details.prepend(summary);
  return details;
}

function renderRuns(data) {
  const groups = new Map();
  for (const run of data.runs) {
    const key = JSON.stringify([run.provider, run.model]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(run);
  }
  runs.replaceChildren();
  if (!groups.size) runs.append(element("p", "empty-inline", "No saved evaluator runs."));
  for (const group of groups.values()) {
    const section = element("section", "stack run-group");
    const { provider, model } = group[0];
    const heading = element("h3", "", `${provider} · ${model}`);
    if (provider === "fake") heading.append(element("span", "tag", "Scripted"));
    section.append(heading, ...group.map(renderRun));
    runs.append(section);
  }
  if (data.unreadable) runs.append(element("p", "meta", `${data.unreadable} run folder(s) could not be read.`));
}

function description(label, text) {
  const item = element("div");
  item.append(element("dt", "", label), element("dd", "", text));
  return item;
}

function renderAttempt(attempt) {
  const article = element("article", "attempt");
  const meta = element("div", "attempt-meta", `Round ${attempt.round} · ${attempt.provider} · ${attempt.model}`);
  if (attempt.provider === "fake" || attempt.model === "fake-scripted") {
    meta.append(element("span", "tag", "Scripted"));
  }
  article.append(meta, element("h4", "", attempt.what));
  const comparison = element("dl", "comparison");
  const expected = attempt.expected || attempt.predicted.join(", ");
  const observed = attempt.observed || [
    attempt.fixed.length ? `Fixed: ${attempt.fixed.join(", ")}` : "No predicted tasks fixed.",
    attempt.missed.length ? `Missed: ${attempt.missed.join(", ")}` : "",
    attempt.regressions.length ? `Regressions: ${attempt.regressions.join(", ")}` : "",
  ].filter(Boolean).join(" ");
  comparison.append(description("Expected", expected), description("Observed", observed));
  article.append(comparison);
  if (attempt.note) article.append(element("p", "meta", attempt.note));
  return article;
}

function renderMemory(data) {
  memory.replaceChildren();
  if (!data.problems.length) memory.append(element("p", "empty-inline", "No SIM entries."));
  for (const problem of data.problems) {
    const group = element("section", "problem");
    group.append(element("h3", "", problem.name), ...problem.attempts.map(renderAttempt));
    memory.append(group);
  }
  for (const note of data.evaluation_notes ?? []) {
    const details = element("details", "record");
    details.append(
      element("summary", "", `Scoring change · ${note.task}`),
      element("p", "meta", note.old_check),
      element("p", "meta", note.new_check),
    );
    memory.append(details);
  }
}

for (const [url, target, render] of [
  ["/api/results", runs, renderRuns], ["/api/sim", memory, renderMemory],
]) {
  getJSON(url).then(render).catch(() => {
    target.replaceChildren(element("p", "empty-inline", "Could not load this section."));
  }).finally(() => target.setAttribute("aria-busy", "false"));
}
