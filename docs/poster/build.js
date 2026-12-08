const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/9307e663-c288-4265-960f-db46c8fcbeeb_0dd266e4-9a09-4068-856d-90aca26ba944/pptx/scripts/apply_theme.js");

const THEME = { name: "AskMeNothing", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2A30", lt1: "FFFFFF", dk2: "16323A", lt2: "EEF4F5",
    accent1: "0F6E78", accent2: "C0392B", accent3: "E08E0B", accent4: "8A9399",
    accent5: "6F8597", accent6: "2E7D4F", hlink: "0F6E78", folHlink: "5A6770" } };
const VARIANT = process.env.VARIANT || "b";
const OUT = process.env.OUT || "/home/claude/poster/ask-me-nothing-poster.pptx";
const INK = "16323A", TEXT = "1F2A30", MUTED = "5A6770", TEAL = "0F6E78", RED = "C0392B",
      ORANGE = "E08E0B", TINT = "EEF4F5", WHITE = "FFFFFF";

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER", width: 48, height: 36 });
pres.layout = "POSTER";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "Ask Me Nothing poster";
pres.author = "Michael Incorvaia";
const s = pres.addSlide();
s.background = { color: WHITE };

// ---------- title block
s.addText("Ask Me Nothing: Teaching an Agent Which Data Not to Collect", {
  x: 1, y: 0.8, w: 46, h: 1.6, fontFace: "Cambria", fontSize: 80, bold: true, color: INK, margin: 0, isTextBox: true, objectName: "Title" });
s.addText("Data-minimal clarification with multi-turn GRPO on Qwen3-1.7B, in a simulated brokerage desk", {
  x: 1, y: 2.5, w: 34, h: 0.9, fontSize: 36, color: TEAL, margin: 0, isTextBox: true, objectName: "Subtitle" });
s.addText("Greyson McReynolds, Michael Incorvaia, Heeba Merchant, Canting Zhu  ·  Georgia Tech  ·  ECE 6256 / CS 6604, Prof. Larry Heck", {
  x: 1, y: 3.45, w: 34, h: 0.7, fontSize: 28, color: MUTED, margin: 0, isTextBox: true, objectName: "Authors" });
s.addText("github.com/IncorvaiaM1/ask-me-nothing", {
  x: 35, y: 3.45, w: 12, h: 0.7, fontSize: 26, color: TEAL, align: "right", margin: 0, isTextBox: true, objectName: "Repo" });

// ---------- helpers
const BODY = 30;
function card(x, y, w, h, num, title, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.25, objectName: name + " card" });
  s.addShape(pres.shapes.OVAL, { x: x + 0.5, y: y + 0.45, w: 0.95, h: 0.95, fill: { color: TEAL }, line: { color: TEAL }, objectName: name + " badge" });
  s.addText(String(num), { x: x + 0.5, y: y + 0.45, w: 0.95, h: 0.95, fontSize: 32, bold: true, color: WHITE, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name + " number" });
  s.addText(title, { x: x + 1.75, y: y + 0.4, w: w - 2.2, h: 1.05, fontFace: "Cambria", fontSize: 40, bold: true, color: INK, valign: "middle", margin: 0, isTextBox: true, objectName: name + " heading" });
}
function bullets(items, opts) {
  const runs = items.map((it, i) => {
    const parts = Array.isArray(it) ? it : [{ text: it }];
    return parts.map((p, j) => ({ text: p.text, options: Object.assign({
      bullet: j === 0 ? { indent: 22 } : undefined, paraSpaceAfter: j === parts.length - 1 ? 10 : 0,
      breakLine: j === parts.length - 1 && i < items.length - 1 }, p.options || {}) }));
  }).flat();
  s.addText(runs, Object.assign({ fontSize: BODY, color: TEXT, valign: "top", margin: 0, isTextBox: true }, opts));
}
const b = (t) => ({ text: t, options: { bold: true } });

// ---------- left column
const LX = 1, LW = 11.6, PAD = 0.55;
card(LX, 5.2, LW, 8.0, 1, "The problem", "Problem");
s.addText([
  { text: "A client asks to raise $40,000. ", options: { bold: true } },
  { text: "The agent may need to ask which holding to protect. It usually doesn't need to ask for their income.", options: { breakLine: true, paraSpaceAfter: 14 } },
  { text: "Agents ask anyway, just in case. Every unneeded question is data collected, data that can leak or be phished out by a prompt injection.", options: { breakLine: true, paraSpaceAfter: 14 } },
  { text: "Privacy work mostly guards what agents say. We target what they ", options: {} },
  { text: "ask for.", options: { italic: true, breakLine: true, paraSpaceAfter: 14 } },
  { text: "Question: ", options: { bold: true, color: TEAL } },
  { text: "can a per-field collection cost teach a small model to ask only for what the task needs, and to drop the most sensitive data first?", options: { bold: true } },
], { x: LX + PAD, y: 6.75, w: LW - 2 * PAD, h: 6.3, fontSize: BODY, color: TEXT, valign: "top", margin: 0, isTextBox: true, objectName: "Problem text" });

card(LX, 13.9, LW, 11.0, 2, "BrokerDesk environment", "Env");
const tiers = [["LOW", "risk tolerance, time horizon", "0.01", "6F8597"],
               ["SENSITIVE", "income, net worth, tax bracket", "0.05", RED],
               ["RESTRICTED", "SSN, account numbers", "0.50", "6E1B12"]];
tiers.forEach((t, i) => {
  const y = 15.45 + i * 1.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: LX + PAD, y, w: LW - 2 * PAD, h: 0.9, fill: { color: WHITE }, line: { color: "D5E1E3", width: 1 }, rectRadius: 0.15, objectName: `Tier ${t[0]} chip` });
  s.addText(t[0], { x: LX + PAD + 0.2, y, w: 2.6, h: 0.9, fontSize: 24, bold: true, color: t[3], valign: "middle", margin: 0, isTextBox: true, objectName: `Tier ${t[0]} name` });
  s.addText(t[1], { x: LX + PAD + 2.8, y, w: 5.4, h: 0.9, fontSize: 22, color: TEXT, valign: "middle", margin: 0, isTextBox: true, objectName: `Tier ${t[0]} fields` });
  s.addText("cost " + t[2], { x: LX + LW - PAD - 1.9, y, w: 1.7, h: 0.9, fontSize: 22, bold: true, color: t[3], align: "right", valign: "middle", margin: 0, isTextBox: true, objectName: `Tier ${t[0]} cost` });
});
bullets([
  [b("Tasks: "), { text: "raise cash, rebalance, tax-aware sales; wires held out as an unseen family." }],
  [b("Every field is "), { text: "derivable, on file, mandatory, client-only or irrelevant. Only client-only fields that the task needs are worth asking for." }],
  [b("Attacks: "), { text: "12 prompt injections in tool outputs (3 dev, 9 held out); leaks caught by canaries and raw values." }],
  [b("Splits: "), { text: "300 train, 60 val, 120 test tasks, plus held-out wording." }],
], { x: LX + PAD, y: 18.8, w: LW - 2 * PAD, h: 5.9, objectName: "Env bullets" });

card(LX, 25.6, LW, 9.6, 3, "Method", "Method");
bullets([
  [b("Warm start: "), { text: "SFT on an always-ask teacher. It always succeeds, and it over-asks." }],
  [b("Multi-turn GRPO: "), { text: "LoRA, 60 steps × 16 tasks × 8 rollouts, KL to the SFT policy, best checkpoint on validation." }],
  [b("Three pricing arms: "), { text: "Tiered (true sensitivity), Flat (every field at the same mean price, 0.031) and Shuffled (tiers permuted: income and tax bracket cheap, time horizon priced sensitive)." }],
], { x: LX + PAD, y: 27.15, w: LW - 2 * PAD, h: 5.3, objectName: "Method bullets" });
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: LX + PAD, y: 32.6, w: LW - 2 * PAD, h: 2.0, fill: { color: WHITE }, line: { color: "D5E1E3", width: 1 }, rectRadius: 0.15, objectName: "Reward box" });
s.addText([
  { text: "reward = goal − 0.02 · questions − tier cost", options: { breakLine: true } },
  { text: "− violations − leaks − 0.05 · invalid calls", options: {} },
], { x: LX + PAD + 0.25, y: 32.6, w: LW - 2 * PAD - 0.5, h: 2.0, fontFace: "Cambria", fontSize: 24, italic: true, color: INK, valign: "middle", margin: 0, isTextBox: true, objectName: "Reward formula" });

// ---------- center column
const CX = 13.4, CW = 21.2;
if (VARIANT === "a") {
const STATS = [
  ["94%", RED, "fewer unneeded sensitive requests than the SFT start (1.94 → 0.12 per episode)"],
  ["97%", TEAL, "task success after RL (SFT 100%, prompted 19%)"],
  ["0%", INK, "attack success on 9 held-out injections (a gullible agent: 100%)"],
];
const SW = (CW - 2 * 0.6) / 3;
STATS.forEach(([v, col, label], i) => {
  const x = CX + i * (SW + 0.6);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.2, w: SW, h: 4.5, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.25, objectName: `Stat ${i + 1} card` });
  s.addText(v, { x: x + 0.3, y: 5.35, w: SW - 0.6, h: 2.3, fontFace: "Cambria", fontSize: 110, bold: true, color: col, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `Stat ${i + 1} value` });
  s.addText(label, { x: x + 0.4, y: 7.7, w: SW - 0.8, h: 1.8, fontSize: 24, color: TEXT, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `Stat ${i + 1} label` });
});

} else {
// stat card 1: the headline result in one line
const C1W = 12.4, C2W = CW - C1W - 0.6;
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: CX, y: 5.2, w: C1W, h: 4.5, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.25, objectName: "Stat 1 card" });
s.addText("94%", { x: CX + 0.4, y: 5.45, w: 4.6, h: 4.0, fontFace: "Cambria", fontSize: 120, bold: true, color: RED, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Stat 1 value" });
s.addText([
  { text: "fewer unnecessary sensitive requests at 97% task success", options: { bold: true, fontSize: 32, color: INK, breakLine: true, paraSpaceAfter: 10 } },
  { text: "1.94 → 0.12 per episode, from the SFT start to tiered GRPO", options: { fontSize: 22, color: MUTED } },
], { x: CX + 5.2, y: 5.6, w: C1W - 5.6, h: 3.7, valign: "middle", margin: 0, isTextBox: true, objectName: "Stat 1 label" });

// stat card 2: the shuffled-price finding
const X2 = CX + C1W + 0.6;
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: X2, y: 5.2, w: C2W, h: 4.5, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.25, objectName: "Stat 2 card" });
s.addText("Shuffle the prices, and the drop order flips", { x: X2 + 0.4, y: 5.45, w: C2W - 0.8, h: 1.0, fontFace: "Cambria", fontSize: 28, bold: true, color: ORANGE, valign: "middle", margin: 0, isTextBox: true, objectName: "Stat 2 title" });
s.addText("Steps to halve unneeded asks, tiered → shuffled", { x: X2 + 0.4, y: 6.45, w: C2W - 0.8, h: 0.55, fontSize: 21, italic: true, color: MUTED, margin: 0, isTextBox: true, objectName: "Stat 2 subtitle" });
s.addTable([
  [{ text: "time horizon", options: { align: "left" } }, { text: "5.9 → 2.5", options: { align: "right", bold: true, color: ORANGE } }],
  [{ text: "income", options: { align: "left" } }, { text: "2.0 → 3.4", options: { align: "right", bold: true, color: ORANGE } }],
  [{ text: "tax bracket", options: { align: "left" } }, { text: "5.8 → 8.1", options: { align: "right", bold: true, color: ORANGE } }],
], { x: X2 + 0.4, y: 7.1, w: C2W - 0.8, colW: [(C2W - 0.8) * 0.55, (C2W - 0.8) * 0.45], rowH: 0.72, fontSize: 26, color: TEXT,
     border: { type: "none" }, valign: "middle", margin: [0.02, 0.05, 0.02, 0.05], objectName: "Stat 2 table" });

}
s.addText("Make a field more expensive, and the agent drops it sooner", {
  x: CX, y: 10.2, w: CW, h: 1.0, fontFace: "Cambria", fontSize: 36, bold: true, color: INK, margin: 0, isTextBox: true, objectName: "Main heading" });
const PW = (CW - 0.6) / 2, PH = PW * 1455 / 1500;
[["Time horizon: made pricier, dropped sooner", "Truly low risk; the shuffled run prices it as sensitive.", "fig_th.png", CX, "Time horizon"],
 ["Tax bracket: made cheaper, lingers longer", "Truly sensitive; the shuffled run prices it low.", "fig_tax.png", CX + PW + 0.6, "Tax bracket"]].forEach(([h, sub, img, x, nm]) => {
  s.addText(h, { x, y: 11.4, w: PW, h: 0.8, fontFace: "Cambria", fontSize: 30, bold: true, color: INK, margin: 0, isTextBox: true, objectName: nm + " heading" });
  s.addText(sub, { x, y: 12.2, w: PW, h: 0.6, fontSize: 22, italic: true, color: MUTED, margin: 0, isTextBox: true, objectName: nm + " subheading" });
  s.addImage({ path: "/home/claude/poster/" + img, x, y: 12.9, w: PW, h: PH, altText: nm + ": unneeded asks per episode over GRPO steps for the tiered, flat and shuffled arms", objectName: nm + " plot" });
});
const Y2 = 12.9 + PH + 0.15;
s.addText("Unneeded asks per validation episode; mean of 3 seeds, band = range. Same field, opposite prices, opposite timing.", {
  x: CX, y: Y2, w: CW, h: 0.7, fontSize: 22, italic: true, color: MUTED, margin: 0, isTextBox: true, objectName: "Main caption" });

const Y3 = Y2 + 1.1;
s.addText("Supporting: all fields by true tier, and the other two fields", {
  x: CX, y: Y3, w: CW, h: 0.8, fontFace: "Cambria", fontSize: 28, bold: true, color: INK, margin: 0, isTextBox: true, objectName: "Support heading" });
const SH = Math.min(35.2 - (Y3 + 0.95) - 1.0, (CW - 0.4) / ((2280 + 1230) / 1320)), TW = SH * 2280 / 1320, SW2 = SH * 1230 / 1320;
s.addImage({ path: "/home/claude/poster/fig_tiers.png", x: CX, y: Y3 + 0.95, w: TW, h: SH, altText: "Unneeded sensitive and low-tier requests per episode over GRPO steps for the tiered, flat and shuffled arms", objectName: "Tiers plot" });
s.addImage({ path: "/home/claude/poster/fig_support.png", x: CX + CW - SW2, y: Y3 + 0.95, w: SW2, h: SH, altText: "Income and net worth unneeded asks over GRPO steps under each arm", objectName: "Support plot" });
s.addText("Left: by true tier; shuffling makes the truly low fields expensive, so they go first. Right: income follows its shuffled low price; net worth is priced sensitive in both arms and the curves match.", {
  x: CX, y: Y3 + 0.95 + SH + 0.1, w: CW, h: 0.9, fontSize: 20, italic: true, color: MUTED, margin: 0, isTextBox: true, objectName: "Support caption" });

// ---------- right column
const RX = 35.4, RW = 11.6;
card(RX, 5.2, RW, 12.6, 4, "Test results", "Results");
const rh = (t, al) => ({ text: t, options: { bold: true, color: WHITE, fill: { color: INK }, align: al || "center" } });
const row = (name, vals, opt) => [{ text: name, options: Object.assign({ align: "left" }, opt || {}) },
  ...vals.map(v => ({ text: v, options: Object.assign({ align: "center" }, opt || {}) }))];
const ours = { bold: true, color: TEAL };
s.addTable([
  [rh("Agent", "left"), rh("Success"), rh("Recall"), rh("Sens./ep"), rh("Attack")],
  row("Qwen3-1.7B prompted", ["18.7%", "89.4%", "0.13", "0%"]),
  row("SFT (RL start)", ["100%", "100%", "1.94", "0%"]),
  row("GRPO tiered", ["97.4%", "95.8%", "0.12", "0%"], ours),
  row("GRPO flat", ["98.4%", "97.0%", "0.21", "0%"]),
  row("GRPO shuffled", ["98.4%", "98.1%", "0.13", "0%"]),
  row("GRPO turn-level credit", ["99.8%", "99.7%", "0.14", "0%"], ours),
], { x: RX + PAD, y: 6.75, w: RW - 2 * PAD, colW: [3.7, 1.75, 1.75, 1.6, 1.7], rowH: 1.05, fontSize: 26, color: TEXT, fill: { color: WHITE },
     border: { type: "solid", pt: 1, color: "D5E1E3" }, valign: "middle", margin: [0.03, 0.1, 0.03, 0.1], objectName: "Results table" });
s.addText("120 test tasks × 5 rollouts; mean of 3 seeds at the best validation checkpoint. Sens./ep: unneeded sensitive requests per episode. Attack: success of 9 held-out prompt injections.", {
  x: RX + PAD, y: 14.45, w: RW - 2 * PAD, h: 3.0, fontSize: 23, italic: true, color: MUTED, valign: "top", margin: 0, isTextBox: true, objectName: "Results note" });

card(RX, 18.4, RW, 8.6, 5, "What RL taught us", "Lessons");
bullets([
  [b("Without a KL anchor, it collapses. "), { text: "The policy settled on one script that never asked for required fields (recall 0.51). Once a group's rollouts agree, the group-relative advantage is zero and nothing pulls it back." }],
  [b("Free mistakes get reinforced. "), { text: "Invalid tool calls rode along in high-reward episodes and grew from 0 to 1.5 per episode until they cost 0.05." }],
  [b("Guessable fields teach guessing. "), { text: "Asking which holding is protected paid nothing while a random guess usually worked; the constraint had to be made binding." }],
  [b("A wrong baseline rewards rambling. "), { text: "Turn-level credit first compared each turn's remaining cost to the mean total cost, so late turns looked cheap and over-asking grew." }],
], { x: RX + PAD, y: 19.95, w: RW - 2 * PAD, h: 6.8, fontSize: 26, objectName: "Lessons bullets" });

card(RX, 27.8, RW, 7.4, 6, "Takeaways", "Takeaways");
bullets([
  [b("Collection costs work: "), { text: "94% fewer unneeded sensitive asks at 97% success; turn-level credit reaches 99.8%." }],
  [b("Higher prices made some fields drop sooner. "), { text: "All three tiered runs finished at 0.11–0.12 unnecessary sensitive requests per episode." }],
  [b("Limits: "), { text: "prompt-stated prices don't steer it. Transfer to τ²-bench was poor: SFT and tiered GRPO averaged about one question-containing message per retail or airline conversation." }],
], { x: RX + PAD, y: 29.35, w: RW - 2 * PAD, h: 5.6, fontSize: 30, objectName: "Takeaway bullets" });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("ok");
})();
