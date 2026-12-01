// Update the existing editable poster, preserving its layout and source assets.
// Usage: node docs/poster/build.js [output.pptx]
// ARTIFACT_TOOL_MODULE_DIR may point to a runtime's @oai/artifact-tool package.
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const {pathToFileURL} = require('node:url');
const {execFileSync} = require('node:child_process');

(async () => {
  const root = path.resolve(__dirname, '../..');
  const runtimeModules = path.join(os.homedir(), '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules');
  const moduleDir = process.env.ARTIFACT_TOOL_MODULE_DIR || path.join(runtimeModules, '@oai/artifact-tool');
  const pkg = JSON.parse(await fs.readFile(path.join(moduleDir, 'package.json'), 'utf8'));
  const {FileBlob, PresentationFile} = await import(pathToFileURL(path.join(moduleDir, pkg.exports['.'])).href);
  let data;
  try {
    await fs.access(path.join(root, 'runs/grpo/tiered-Qwen3-1.7B-s0/log.jsonl'));
    data = JSON.parse(execFileSync(process.env.PYTHON || 'python3', [path.join(__dirname, 'sync_data.py')], {encoding:'utf8'}));
  } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    data = JSON.parse(await fs.readFile(path.join(__dirname, 'poster-data.json'), 'utf8'));
    console.warn('Local training logs unavailable. Using committed poster-data.json.');
  }
  const source = path.join(__dirname, 'ask-me-nothing-poster.pptx');
  const out = path.resolve(process.argv[2] || path.join(__dirname, 'ask-me-nothing-poster-updated.pptx'));
  if (out === source) throw new Error('Choose an output path different from the source template.');
  const p = await PresentationFile.importPptx(await FileBlob.load(source));
  const slide = p.slides.items[0];
  const records = (await p.inspect({kind:'textbox,table,image',maxChars:100000})).ndjson.split('\n').filter(Boolean).map(JSON.parse);
  function find(name) {
    const r = records.find(r => r.name === name);
    if (!r) throw new Error(`Missing template object: ${name}`);
    return p.resolve(r.id);
  }
  function text(name, value) {
    const shape = find(name);
    const record = records.find(r => r.name === name);
    shape.text.replace(record.text, value);
    return shape;
  }
  function paragraphs(name, values, size=40) {
    const shape = find(name);
    shape.text.style = {fontSize:size,typeface:'Calibri',color:'#1F2A30',bold:false};
    shape.text = values.map(([label, body]) => ({spaceAfter:24, runs:[
      {run:label,style:{bold:true}}, {run:body,style:{bold:false}}
    ]}));
  }
  text('Authors', 'Greyson McReynolds, Michael Incorvaia, Heeba Merchant, Canting Zhu');
  text('Repo', 'Georgia Tech | ECE 6256 / CS 6604\ngithub.com/IncorvaiaM1/ask-me-nothing');
  // The two author/repository lines fit in the existing header band.
  find('Repo').text.style = {fontSize:27,typeface:'Calibri',color:'#0F6E78',alignment:'right'};
  text('Stat 1 value', `${Math.round(data.sensitive_reduction*100)}%`);
  text('Stat 1 label', `fewer unneeded sensitive requests than SFT (1.94 to ${data.rows[6][2].toFixed(2)} per episode)`);
  text('Stat 2 value', data.rows[6][0].toFixed(3));
  text('Stat 2 label', 'Tiered task success (SFT 1.000, prompted 0.187)');
  text('Stat 3 label', 'attack success on 9 held-out injections (SFT also 0.00)');
  text('Fig 1 heading', 'Sensitivity prices change which fields the agent stops requesting first');
  text('Fig 1 caption', 'Unneeded profile-field requests per validation episode, grouped by true sensitivity. Mean of 3 seeds, band = range. Relative to their starting rates, sensitive requests fall earlier under tiered pricing.');
  text('Fig 2 heading', 'Field-specific learning curves under different prices');
  text('Fig 2 caption', 'Under shuffled prices, income and tax bracket cost less and persist longer. Time horizon costs more and falls earlier. Net worth has a sensitive-tier price in both arms. Mean of 3 seeds.');
  const table = find('Results table');
  data.rows.forEach((values,r) => values.forEach((v,c) => table.cells.set(r+1,c+1,v.toFixed(c===0?3:2))));
  text('Results note', '120 test tasks x 5 rollouts per condition. All GRPO rows: mean of 3 seeds, best validation checkpoint. Sens./ep: unneeded sensitive field requests. Attack: held-out attack success. Updated Nov 30.');
  const drop = find('Drop order table');
  ['income','tax_bracket','net_worth','time_horizon','selectivity'].forEach((f,r) => {
    ['tiered','flat','shuffled'].forEach((a,c) => {
      const n=data.learning_order[a][f];
      drop.cells.set(r+1,c+1,(f==='selectivity' && n>0?'+':'')+n.toFixed(f==='selectivity'?2:1));
    });
  });
  text('Lessons heading', 'Extensions and transfer');
  paragraphs('Lessons bullets', [
    ['Ablations completed (seed 0). ', `Success: no collection cost ${(data.ablations.no_collection_cost*100).toFixed(1)}%, turn-level credit ${(data.ablations.turn*100).toFixed(1)}%, steerable ${(data.ablations.steerable*100).toFixed(1)}%. Cost scanning shows no clear monotonic response.`],
    ['LLM clients tested. ', `Tiered seed 0 succeeds on ${(Math.min(...Object.values(data.tiered_llm_success))*100).toFixed(1)}% to ${(Math.max(...Object.values(data.tiered_llm_success))*100).toFixed(1)}% across four personas (120 tasks each). Verbose replies are hardest.`],
    ['Unseen tasks remain difficult. ', `Tiered seed 0 succeeds on ${(data.tiered_unseen_success*100).toFixed(1)}% of 60 wire-transfer tasks. External tau2-bench and 4B results are still pending.`]
  ],38);
  text('Takeaways heading', 'Findings and limits');
  paragraphs('Takeaway bullets', [
    ['Data minimization. ', 'Tiered cuts unneeded sensitive requests by 94%, with 97.4% success versus 100% for SFT.'],
    ['Early learning order. ', 'Tiered sheds sensitive requests earlier. Flat varies across seeds, and shuffled reaches a similar final rate.'],
    ['Scope. ', 'SFT and RL both have zero attack success here. Verbatim leak checks do not establish a general privacy guarantee.']
  ],38);
  if (process.env.UPDATE_POSTER_FIGURES === '1') {
    for (const [name, file] of [['Fig 1','fig_tiers.png'],['Fig 2','fig_fields.png']]) {
      const image = find(name);
      const frame = image.frame, crop = image.crop, fit = image.fit;
      const bytes = await fs.readFile(path.join(__dirname,file));
      image.replace({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType:'image/png',alt:image.alt,fit});
      image.frame = frame; image.crop = crop;
    }
  }
  const prior = slide.speakerNotes.text || '';
  slide.speakerNotes.text = prior + '\nUpdated 2026-11-30 from results/*.summary.json and runs/grpo/*/log.jsonl. Data snapshot: poster-data.json. Author list follows docs/milestone/milestone.tex. Main RL results use 3 seeds, 120 tasks and 5 rollouts per condition. LLM and unseen transfer use seed 0 and one rollout per task. Existing 3-seed chart assets and layout retained. Zero observed attack success also holds for SFT. Cost scans do not show a clear monotonic response.\n' + JSON.stringify(data);
  await fs.mkdir(path.dirname(out),{recursive:true});
  await (await PresentationFile.exportPptx(p)).save(out);
  await fs.writeFile(path.join(__dirname,'poster-data.json'),JSON.stringify(data,null,2)+'\n');
  console.log(out);
})().catch(e=>{console.error(e);process.exitCode=1;});
