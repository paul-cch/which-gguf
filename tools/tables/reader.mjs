// Process the verified bytes in a worker. Keep one row group at a time in memory.
import { parquetMetadata, parquetRead } from 'hyparquet';
import { decompress } from 'fzstd';
import '../../docs/data/filters.js';

const query = globalThis.TableQuery;
const compressors = { ZSTD: bytes => decompress(bytes) };

function scalar(x) {
  if (typeof x !== 'bigint') return x ?? null;
  const n = Number(x);
  if (!Number.isSafeInteger(n)) throw Error('Integer outside the supported range.');
  return n;
}
function jsonValue(x) {
  if (Array.isArray(x)) return x.map(jsonValue);
  if (x && typeof x === 'object') {
    return Object.fromEntries(Object.entries(x).map(([k,v]) => [k,jsonValue(v)]));
  }
  return scalar(x);
}
export function open(meta,file) {
  if (file.byteLength !== meta.size) throw Error('File size mismatch.');
  const metadata = parquetMetadata(file);
  if (Number(metadata.num_rows) !== meta.rows) throw Error('Row count mismatch.');
  let count = 0;
  const groups = metadata.row_groups.map(g => {
    const start = count;
    count += Number(g.num_rows);
    return [start,count];
  });
  if (count !== meta.rows) throw Error('Row group count mismatch.');
  return {meta, file, metadata, groups, key:'', matches:null};
}

async function chunks(db, group, columns) {
  const values = [];
  await parquetRead({file:db.file, metadata:db.metadata, compressors, columns,
    rowStart:group[0], rowEnd:group[1], onChunk:c=>values.push(c)});
  return values;
}

async function scan(db,state) {
  const key = JSON.stringify([state.filters,state.sort,state.desc]);
  if (key===db.key) return db.matches;
  const tests = new Map();
  for (const f of state.filters) {
    const [field,op,value] = query.parseFilter(db.meta,f);
    if (!tests.has(field)) tests.set(field,[]);
    tests.get(field).push(query.predicate(op,value));
  }
  const fields = new Set(tests.keys());
  const n = db.meta.rows;
  const sortBy = state.sort && new Array(n);
  if (sortBy) fields.add(state.sort);
  let rows = null;
  if (fields.size) {
    const included = new Uint8Array(n).fill(1);
    const visited = new Map([...fields].map(k=>[k,0]));
    for (const group of db.groups) {
      const blocks = await chunks(db,group,[...fields]);
      for (const {columnName:k, columnData:values, rowStart} of blocks) {
        const checks = tests.get(k);
        visited.set(k,visited.get(k)+values.length);
        for (let i=0; i<values.length; i++) {
          const index = rowStart+i;
          const v = scalar(values[i]);
          if (state.sort===k) sortBy[index]=v;
          if (!checks || !included[index]) continue;
          for (const match of checks) {
            if (!match(v)) { included[index]=0; break; }
          }
        }
      }
    }
    for (const seen of visited.values()) if (seen!==n) throw Error('Incomplete column.');
    let size=0;
    for (let i=0;i<n;i++) size+=included[i];
    rows = new Uint32Array(size);
    for (let i=0,j=0;i<n;i++) if (included[i]) rows[j++]=i;
    if (sortBy) rows.sort((a,b)=>query.compare(sortBy[a],sortBy[b],state.desc) || a-b);
  }
  db.key=key;
  db.matches=rows;
  return rows;
}

// Sorted results may touch distant row groups. Only materialize the requested rows.
async function pick(db,ids) {
  const out = ids.map(index=>({index,values:{}}));
  const fields = Object.keys(db.meta.fields);
  const ordered = [...out].sort((a,b)=>a.index-b.index);
  let first = 0;
  for (const group of db.groups) {
    if (first===ordered.length) break;
    if (ordered[first].index>=group[1]) continue;
    let end=first;
    while (end<ordered.length && ordered[end].index<group[1]) end++;
    const blocks=await chunks(db,group,undefined);
    for (const {columnName:k, columnData:values, rowStart,rowEnd} of blocks) {
      for (let j=first;j<end;j++) {
        const row=ordered[j];
        if (row.index>=rowStart && row.index<rowEnd) row.values[k]=jsonValue(values[row.index-rowStart]);
      }
    }
    first=end;
  }
  for (const row of out) {
    if (!fields.every(key=>Object.hasOwn(row.values,key))) throw Error('Incomplete row.');
  }
  return out;
}

export async function select(db,input,download=false) {
  const state=query.clean(input);
  if (state.table!==db.meta.id) throw Error('Choose a table again.');
  const matches=await scan(db,state);
  const total=matches?.length ?? db.meta.rows;
  const pages=Math.max(1,Math.ceil(total/query.pageSize));
  const page=Math.min(state.page,pages);
  if (download && total>5000) throw Error('Narrow to 5,000 rows or use the DuckDB query.');
  const offset=download?0:(page-1)*query.pageSize;
  const limit=download?total:Math.min(total-offset,query.pageSize);
  const ids=Array.from({length:limit},(_,i)=>matches?matches[offset+i]:offset+i);
  const rows=await pick(db,ids);
  if (download) {
    const blob=new Blob(rows.map(r=>JSON.stringify(r.values)+'\n'),{type:'application/x-ndjson'});
    return {total,blob};
  }
  return {total,pages,page,rows};
}
