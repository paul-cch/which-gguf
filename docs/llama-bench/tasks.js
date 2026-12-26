/* Look up only the Pi run identified by the index. The source also has terminus-2 rows. */
'use strict';
const BenchTasks = (coding => {
  function byModel(rows) {
    const result=new Map(rows.map(r=>[r.model,r]));
    if (result.size!==rows.length) throw Error('Duplicate benchmark model');
    return result;
  }

  function combine(keys,terminal,index,details,speed) {
    const scores=coding.match({keys:new Set(keys)},terminal,index.rows,index.unranked);
    const runs=byModel(terminal), tokens=byModel(details), rates=byModel(speed);
    const joined=new Map();
    for (const [key,x] of scores) {
      const t=runs.get(x.model), r=rates.get(x.model), d=tokens.get(x.deepswe_model);
      if (!r || r.key!==x.key || r.deepswe_model!==x.deepswe_model ||
          JSON.stringify(t.tb21_runs)!==JSON.stringify(r.tok_s_runs) ||
          r.tb21_trials!==x.tb21_attempt_scored[0] || r.deepswe_trials!==x.deepswe_attempt_scored[0] ||
          ![r.tok_s,r.tok_s_p10,r.tok_s_p90].every(n=>Number.isFinite(n) && n>0) ||
          r.tok_s<r.tok_s_p10 || r.tok_s>r.tok_s_p90 ||
          !Number.isInteger(r.tok_s_responses) || r.tok_s_responses<1 ||
          ['tb21','deepswe'].some(k=>!Number.isInteger(r[k+'_timeouts']) ||
            r[k+'_timeouts']<0 || r[k+'_timeouts']>r[k+'_trials']))
        throw Error('Unexpected first attempt for '+key);
      // OpenEvals either omits the repository or uses JSON null when it has no value.
      // Require an exact match when provided. Keep checking the Pi run in both cases.
      if (d && (d.engine!=='llama.cpp' || d.harness!=='Pi' || d.org!==t.org || d.quant!==t.quant ||
          (d.repo!=null && d.repo!==t.repo) || d.total!==113 ||
          d.pass_rate!==x.deepswe_attempt_scores[0] || d.graded_tasks!==x.deepswe_attempt_scored[0] ||
          ![d.output_tokens_per_task,d.answer_tokens_per_task,d.reasoning_tokens_per_task].every(
            n=>Number.isSafeInteger(n) && n>=0 && n<=1e9) || !d.output_tokens_per_task ||
          Math.abs(d.output_tokens_per_task-d.answer_tokens_per_task-d.reasoning_tokens_per_task)>1))
        throw Error('DeepSWE results do not match the first Pi attempt for '+key);
      joined.set(key,{
        total:d?.output_tokens_per_task??null,reasoning:d?.reasoning_tokens_per_task??null,
        grade:x.deepswe_attempt_scores[0],graded:x.deepswe_attempt_scored[0],
        timedOut:r.deepswe_timeouts,terminalTimeouts:r.tb21_timeouts,terminalTrials:r.tb21_trials,
        rate:r.tok_s,low:r.tok_s_p10,high:r.tok_s_p90,responses:r.tok_s_responses,host:t.serving
      });
    }
    return joined;
  }

  async function load(keys,signal) {
    const rows=await Promise.all(['tb21.json','index.json','results.json','speed.json'].map(
      name=>coding.load(name,signal)));
    return combine(keys,...rows);
  }
  return {combine,load};
})(typeof module==='undefined' ? Coding : require('../coding-models/ranking.js'));
if (typeof module!=='undefined') module.exports=BenchTasks;
