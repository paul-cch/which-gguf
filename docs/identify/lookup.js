/* A digest describes bytes. A manifest can describe several different files. */
'use strict';
class GGUFIndex {
  constructor(data) {
    if (data.version !== 1 || !data.utc || !data.ollama.length || !data.refs.length) {
      throw new Error('Unsupported or incomplete catalog');
    }
    this.utc = data.utc;
    this.files = new Map();
    this.sets = new Map();
    this.manifests = new Map();
    this.tags = new Map();
    this.paths = 0;
    this.repos = new Set(data.refs.map(ref => ref[0])).size;
    const record = (sha, size) => {
      if (!/^[a-f0-9]{64}$/.test(sha) || !Number.isSafeInteger(size) || size < 24) {
        throw new Error('Invalid checksum record');
      }
      if (!this.files.has(sha)) this.files.set(sha, {sha, size, paths: [], layers: []});
      const file = this.files.get(sha);
      if (file.size !== size) throw new Error('Inconsistent lengths');
      return file;
    };
    for (const [sha, [size, entries]] of Object.entries(data.digests)) {
      const file = record(sha, size);
      for (const [ref, name] of entries) {
        const [repo, revision] = data.refs[ref];
        const safePath = name.split('/').every(part => part && part !== '.' && part !== '..');
        if (!/^[\w.-]+\/[\w.-]+$/.test(repo) || !/^[a-f0-9]{40}$/.test(revision) ||
            !safePath || !/\.gguf$/i.test(name) || /[\\\0-\x1f]/.test(name)) {
          throw new Error('Invalid source path');
        }
        const path = {repo, revision, name};
        file.paths.push(path);
        this.paths++;
        const parts = /^(.*)-(\d{5})-of-(\d{5})(\.gguf)$/i.exec(name);
        if (!parts || +parts[2] < 1 || +parts[2] > +parts[3]) continue;
        const key = JSON.stringify([ref, parts[1], parts[3], parts[4]]);
        path.key = key;
        path.part = +parts[2];
        if (!this.sets.has(key)) {
          this.sets.set(key, {repo, revision, prefix: parts[1], total: +parts[3], parts: new Map()});
        }
        const group = this.sets.get(key);
        if (group.parts.has(path.part)) throw new Error('Duplicate part');
        group.parts.set(path.part, {sha, size, path});
      }
    }
    this.hubDigests = this.files.size;
    for (const [tag, id, layers] of data.ollama) {
      if (!/^[a-z0-9_.-]+:[\w.-]+$/.test(tag) || !/^[a-f0-9]{64}$/.test(id) || this.tags.has(tag)) {
        throw new Error('Invalid Ollama entry');
      }
      let manifest = this.manifests.get(id);
      if (!manifest) {
        manifest = {id, tags: [], layers};
        this.manifests.set(id, manifest);
      } else if (JSON.stringify(manifest.layers) !== JSON.stringify(layers)) {
        throw new Error('Inconsistent Ollama aliases');
      }
      this.tags.set(tag, manifest);
      manifest.tags.push(tag);
      for (const [role, sha, size] of layers) {
        if (!['model', 'projector', 'draft'].includes(role)) throw new Error('Unknown layer');
        record(sha, size).layers.push({role, tag, id});
      }
    }
  }

  static link(path) {
    const encoded = path.name.split('/').map(encodeURIComponent).join('/');
    return 'https://huggingface.co/' + path.repo + '/blob/' + path.revision + '/' + encoded;
  }

  static parse(input) {
    const text = input.trim();
    const digest = /^(?:sha256[:-])?([0-9a-f]{12,64})$/i.exec(text);
    if (digest) return {type: 'digest', query: digest[1].toLowerCase()};
    if (/^[a-z0-9][a-z0-9_.-]*:[\w.-]+$/.test(text) && !/^sha256:/i.test(text)) {
      return {type: 'tag', query: text};
    }
    return null;
  }

  lookup(input) {
    const parsed = GGUFIndex.parse(input);
    if (!parsed) return null;
    const {type, query} = parsed;
    if (type === 'tag') {
      return {type, query, files: [], manifests: this.tags.has(query) ? [this.tags.get(query)] : []};
    }
    const matches = map => query.length === 64
      ? (map.has(query) ? [map.get(query)] : [])
      : Array.from(map.keys()).filter(k => k.startsWith(query)).map(k => map.get(k));
    return {type, query, files: matches(this.files), manifests: matches(this.manifests)};
  }

  check(sha, size) {
    const file = this.files.get(sha);
    if (file && file.size !== size) throw new Error('File length differs from catalog');
    return file;
  }

  choices() {
    const repos = new Map();
    for (const group of this.sets.values()) {
      if (group.total < 2 || group.parts.size !== group.total) continue;
      const key = group.repo + '@' + group.revision;
      if (!repos.has(key)) repos.set(key, []);
      repos.get(key).push(group);
    }
    // Even a repository with one complete set can share files with another.
    const offered = Array.from(repos.entries());
    offered.sort(([a], [b]) => a.localeCompare(b, 'en'));
    for (const [, groups] of offered) groups.sort((a, b) => a.prefix.localeCompare(b.prefix, 'en'));
    return new Map(offered);
  }

  static compare(have, want) {
    if (have.parts === want.parts || have.total < 2 || want.total < 2 ||
        have.total !== have.parts.size || want.total !== want.parts.size) {
      throw new Error('Choose two different complete sets');
    }
    const byDigest = new Map();
    for (const part of have.parts.values()) byDigest.set(part.sha, part);
    const parts = [];
    let reuse = 0, total = 0;
    for (let i = 1; i <= want.total; i++) {
      const file = want.parts.get(i);
      const old = byDigest.get(file.sha);
      if (old && old.size !== file.size) throw new Error('Inconsistent lengths');
      total += file.size;
      if (old) reuse += file.size;
      parts.push({file, old});
    }
    if (!Number.isSafeInteger(total)) throw new Error('Unexpected file size');
    return {parts, reuse, total, need: total - reuse};
  }

  alternatives(have) {
    // Follow exact checksums to candidate groups. The name, part number and
    // publisher can all change. Never join parts to create a new target.
    const candidates = new Set();
    for (const {sha} of have.parts.values()) {
      for (const path of this.files.get(sha).paths) {
        const group = this.sets.get(path.key);
        if (group && group.parts !== have.parts && group.total > 1 && group.total === group.parts.size) {
          candidates.add(group);
        }
      }
    }
    const results = Array.from(candidates, group => {
      const {need, reuse} = GGUFIndex.compare(have, group);
      return {group, need, reuse};
    });
    return results.sort((a, b) => a.need - b.need || b.reuse - a.reuse ||
      a.group.repo.localeCompare(b.group.repo, 'en') || a.group.prefix.localeCompare(b.group.prefix, 'en'));
  }

  groups(checked) {
    // Count distinct numbered parts in a single publisher revision. Never infer
    // completeness from local filenames or by mixing two publishers' releases.
    const groups = new Map();
    const seen = new Set(checked);
    for (const sha of seen) {
      for (const path of this.files.get(sha)?.paths || []) {
        if (!path.key || groups.has(path.key)) continue;
        const group = this.sets.get(path.key);
        let present = 0;
        const missing = [];
        for (const part of group.parts.values()) {
          if (seen.has(part.sha)) present++;
          else missing.push(part.path);
        }
        missing.sort((a, b) => a.part - b.part);
        groups.set(path.key, {...group, present, missing, unlisted: group.total - group.parts.size});
      }
    }
    return Array.from(groups.values()).sort((a, b) => b.present / b.total - a.present / a.total);
  }
}
if (typeof module !== 'undefined') module.exports = GGUFIndex;
