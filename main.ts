// nonogram solver
//
// A line solver counts every placement its clue allows under the cells already decided, with two
// exact DP tables, so a cell covered by no placement is empty and one covered by all is filled.
// Rows and columns are swept until the board stops changing. Where guesses remain the search
// picks the line with the fewest placements, commits one whole placement of that line at a time,
// and falls back to a single-cell guess on lines too free to enumerate. The cut-off counts line
// solves, never the clock, so two runs on the same set write the same bytes.
//
// Local run: mkdir -p out
//   MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const CAP = 4503599627370496; // 2^52: placement counts stay exact
const U = 0, F = 1, E = 2;
const ENUM_MAX = 64;         // a line this free is enumerated whole, else a cell is guessed
const WORK_BUDGET = 60000; // line solves per instance: the cut is work, not the clock

interface Puzzle { width: number; height: number; rows: number[][]; cols: number[][] }

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const head = (lines[0] ?? '').trim().split(/\s+/);
  const width = Number(head[0]);
  const height = Number(head[1]);
  let at = 1;
  const clue = (): number[] => {
    const raw = (lines[at++] ?? '').trim();
    return raw === '' || raw === '0' ? [] : raw.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue());
  const cols: number[][] = [];
  for (let x = 0; x < width; x++) cols.push(clue());
  return { width, height, rows, cols };
}

/** Exact placement counting for one line of n cells under a clue of m blocks. */
class LineSolver {
  n = 0;
  W = 1;
  fwd: Float64Array = new Float64Array(4);
  bwd: Float64Array = new Float64Array(4);
  cover: Float64Array = new Float64Array(4);
  cntE: Int32Array = new Int32Array(4);
  diff: Float64Array = new Float64Array(4);
  total = 0;
  work = 0;

  reserve(n: number): void {
    if (this.n >= n + 1) return;
    this.n = n + 1;
    this.W = n + 2;
    const size = this.W * this.W;
    this.fwd = new Float64Array(size);
    this.bwd = new Float64Array(size);
    this.cover = new Float64Array(n + 2);
    this.diff = new Float64Array(n + 2);
    this.cntE = new Int32Array(n + 2);
  }

  /** 0 when the clue has no placement under these cells, 1 otherwise. cover[] is filled. */
  run(blocks: number[], cells: Uint8Array, n: number): number {
    this.reserve(n);
    this.work++;
    const W = this.W;
    const m = blocks.length;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const cover = this.cover;
    const cntE = this.cntE;
    const cap = CAP;

    cntE[0] = 0;
    for (let i = 0; i < n; i++) cntE[i + 1] = cntE[i] + (cells[i] === E ? 1 : 0);

    // fwd[i][j]: the first j blocks fit in cells [0, i)
    fwd[0] = 1;
    for (let j = 1; j <= m; j++) fwd[j] = 0;
    for (let i = 1; i <= n; i++) {
      const c = cells[i - 1];
      fwd[i * W] = c === F ? 0 : fwd[(i - 1) * W];
      for (let j = 1; j <= m; j++) {
        let v = c === F ? 0 : fwd[(i - 1) * W + j];
        const L = blocks[j - 1];
        const s = i - L;
        if (s >= 0 && cntE[i] - cntE[s] === 0) {
          if (s === 0) {
            if (j === 1) v += 1;
          } else if (cells[s - 1] !== F) {
            v += fwd[(s - 1) * W + (j - 1)];
          }
        }
        fwd[i * W + j] = v > cap ? cap : v;
      }
    }

    // bwd[j][i]: blocks j.. end inside cells [i, n), with cell i-1 empty
    for (let i = 0; i <= n; i++) bwd[m * W + i] = 0;
    for (let i = n; i >= 0; i--) {
      let clear = true;
      for (let t = i; t < n; t++) if (cells[t] === F) { clear = false; break; }
      bwd[m * W + i] = clear ? 1 : 0;
    }
    for (let j = m - 1; j >= 0; j--) {
      const L = blocks[j];
      const rowJ = j * W;
      const rowJ1 = (j + 1) * W;
      for (let i = n; i >= 0; i--) {
        let v = i < n && cells[i] !== F ? bwd[rowJ + i + 1] : 0;
        if (i + L <= n && cntE[i + L] - cntE[i] === 0) {
          const trail = i + L;
          if (trail === n) {
            if (j === m - 1) v += 1;
          } else if (cells[trail] !== F) {
            v += bwd[rowJ1 + trail + 1];
          }
        }
        bwd[rowJ + i] = v > cap ? cap : v;
      }
    }

    const total = fwd[n * W + m];
    this.total = total;
    for (let i = 0; i < n; i++) cover[i] = 0;
    if (total === 0) return 0;

    // Every placement covering a cell adds its own count to that cell. A block's span is
    // contiguous, so each placement is one difference-array range, and one prefix sum at the
    // end gives every cell's cover: O(m*n), not one pass per placement.
    const diff = this.diff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < m; j++) {
      const L = blocks[j];
      const rowJ = j * W;
      const rowJ1 = (j + 1) * W;
      for (let s = 0; s + L <= n; s++) {
        let left: number;
        if (s === 0) {
          if (j !== 0) continue;
          left = 1;
        } else {
          if (cells[s - 1] === F) continue;
          left = fwd[(s - 1) * W + j];
        }
        if (left === 0) continue;
        if (cntE[s + L] - cntE[s] !== 0) continue;
        const trail = s + L;
        let right: number;
        if (trail === n) {
          if (j !== m - 1) continue;
          right = 1;
        } else {
          if (cells[trail] === F) continue;
          right = bwd[rowJ1 + trail + 1];
        }
        if (right === 0) continue;
        let w = left * right;
        if (w > cap) w = cap;
        diff[s] += w;
        diff[trail] -= w;
      }
    }
    let running = 0;
    for (let i = 0; i < n; i++) {
      running += diff[i];
      cover[i] = running;
    }
    return 1;
  }
}

class Board {
  w: number;
  h: number;
  cells: Uint8Array;
  rows: number[][];
  cols: number[][];
  lineBuf: Uint8Array;
  solver = new LineSolver();
  queue: Int32Array;
  qHead = 0;
  qTail = 0;
  inQueue: Uint8Array;
  trailIdx: Int32Array;
  trailOld: Uint8Array;
  trailLen = 0;
  total: Float64Array;
  unknown: Int32Array;
  bestCell: Int32Array;
  budget: number;
  budgetLeft: number;
  place: Int32Array;

  constructor(p: Puzzle, budget: number) {
    this.w = p.width;
    this.h = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.cells = new Uint8Array(p.width * p.height);
    this.lineBuf = new Uint8Array(Math.max(p.width, p.height) + 1);
    const lines = p.width + p.height;
    this.queue = new Int32Array(lines + 8);
    this.inQueue = new Uint8Array(lines);
    this.trailIdx = new Int32Array(p.width * p.height + 8);
    this.trailOld = new Uint8Array(p.width * p.height + 8);
    this.total = new Float64Array(lines);
    this.unknown = new Int32Array(lines);
    this.bestCell = new Int32Array(lines).fill(-1);
    this.place = new Int32Array(Math.max(p.width, p.height) + 1);
    this.budget = budget;
    this.budgetLeft = budget;
  }

  push(line: number): void {
    if (this.inQueue[line] === 1) return;
    this.inQueue[line] = 1;
    this.queue[this.qTail++] = line;
  }

  drain(): void {
    if (this.qHead === this.qTail) return;
    if (this.qHead > 0) {
      this.queue.copyWithin(0, this.qHead, this.qTail);
      this.qTail -= this.qHead;
      this.qHead = 0;
    }
  }

  begin(): void {
    this.qHead = 0;
    this.qTail = 0;
    this.inQueue.fill(0);
    for (let i = 0; i < this.w + this.h; i++) this.push(i);
  }

  mark(idx: number, v: number): void {
    this.trailIdx[this.trailLen] = idx;
    this.trailOld[this.trailLen] = this.cells[idx];
    this.trailLen++;
    this.cells[idx] = v;
  }

  undo(mark: number): void {
    const w = this.w;
    while (this.trailLen > mark) {
      this.trailLen--;
      const idx = this.trailIdx[this.trailLen];
      this.cells[idx] = this.trailOld[this.trailLen];
      this.push((idx / w) | 0);
      this.push(this.h + (idx % w));
    }
    this.drain();
  }

  /** Solve every queued line; false on a contradiction. Records each line's stats. */
  propagate(): boolean {
    const w = this.w, h = this.h;
    const cells = this.cells;
    const buf = this.lineBuf;
    const solver = this.solver;
    while (this.qHead < this.qTail) {
      if (this.budgetLeft <= 0) return false;
      const line = this.queue[this.qHead];
      this.qHead++;
      this.inQueue[line] = 0;
      const isRow = line < h;
      const index = isRow ? line : line - h;
      const n = isRow ? w : h;
      if (isRow) {
        const off = line * w;
        for (let x = 0; x < w; x++) buf[x] = cells[off + x];
      } else {
        for (let y = 0; y < h; y++) buf[y] = cells[y * w + index];
      }
      const clue = isRow ? this.rows[index] : this.cols[index];
      if (solver.run(clue, buf, n) === 0) return false;
      this.budgetLeft -= 1;
      const total = solver.total;
      const cover = solver.cover;
      this.total[line] = total;
      let unknown = 0;
      let bestDelta = 2;
      let bestIdx = -1;
      let bestVal = F;
      for (let t = 0; t < n; t++) {
        const idx = isRow ? line * w + t : t * w + index;
        if (cells[idx] !== U) continue;
        unknown++;
        const ratio = cover[t] / total;
        const d = ratio < 0.5 ? 0.5 - ratio : ratio - 0.5;
        if (d < bestDelta) { bestDelta = d; bestIdx = idx; bestVal = ratio >= 0.5 ? F : E; }
      }
      this.unknown[line] = unknown;
      this.bestCell[line] = unknown === 0 ? -1 : bestIdx * 2 + (bestVal === F ? 0 : 1);
      if (unknown === 0) continue;
      for (let t = 0; t < n; t++) {
        const idx = isRow ? line * w + t : t * w + index;
        if (cells[idx] !== U) continue;
        const cv = cover[t];
        let want = U;
        if (cv === 0) want = E;
        else if (cv >= total) want = F;
        if (want === U) continue;
        this.mark(idx, want);
        // the cell changed, so its own line's placements changed too: both are re-solved
        if (isRow) { this.push(h + t); this.push(line); } else { this.push(t); this.push(line); }
      }
      this.drain();
      if (this.qHead > 8192) this.drain();
    }
    return true;
  }

  solved(): boolean {
    const cells = this.cells;
    for (let i = 0; i < cells.length; i++) if (cells[i] === U) return false;
    return true;
  }

  /** The line that leaves the fewest placements per unknown cell. */
  tightestLine(): number {
    const lines = this.w + this.h;
    let best = -1;
    let bestScore = Infinity;
    for (let line = 0; line < lines; line++) {
      const unk = this.unknown[line];
      if (unk <= 0) continue;
      const t = this.total[line];
      const score = (t <= 1 ? 0 : Math.log2(t)) / unk;
      if (score < bestScore) { bestScore = score; best = line; }
    }
    return best;
  }

  /**
   * Write every placement of one line into this.place, L bytes each, and return how many.
   * Only called when the line's placement count is small, so the list fits.
   */
  enumeratePlacements(line: number, limit: number): number {
    const w = this.w, h = this.h;
    const isRow = line < h;
    const index = isRow ? line : line - h;
    const n = isRow ? w : h;
    const cells = this.cells;
    const clue = isRow ? this.rows[index] : this.cols[index];
    const m = clue.length;
    const out: number[] = [];
    const buf = this.place;
    const at = (t: number): number => (isRow ? line * w + t : t * w + index);
    let count = 0;
    const walk = (j: number, pos: number): void => {
      if (count >= limit) return;
      if (j === m) {
        for (let t = pos; t < n; t++) {
          if (cells[at(t)] === F) return;
          buf[t] = 0;
        }
        // record: buf[t] = 1 filled, 0 empty
        const base = count * n;
        for (let t = 0; t < n; t++) out[base + t] = buf[t];
        count++;
        return;
      }
      const L = clue[j];
      const last = n - (m - 1 - j) - L;
      for (let s = pos; s <= last; s++) {
        if (count >= limit) return;
        let ok = true;
        for (let t = pos; t < s; t++) if (cells[at(t)] === F) { ok = false; break; }
        if (!ok) break; // a filled cell pins the start
        for (let t = s; t < s + L; t++) if (cells[at(t)] === E) { ok = false; break; }
        if (!ok) continue;
        for (let t = s; t < s + L; t++) buf[t] = 1;
        walk(j + 1, s + L + 1);
        for (let t = s; t < s + L; t++) buf[t] = 0;
        if (count >= limit) return;
      }
    };
    walk(0, 0);
    for (let k = 0; k < count * n; k++) this.place[k] = out[k]!;
    return count;
  }

  depth = 0;

  dfs(): boolean {
    if (!this.propagate()) return false;
    if (this.budgetLeft <= 0) return false;
    if (this.solved()) return true;
    if (this.depth > 400) return false;
    const line = this.tightestLine();
    if (line < 0) return false;
    const total = this.total[line];
    const w = this.w, h = this.h;
    const isRow = line < h;
    const index = isRow ? line : line - h;
    const n = isRow ? w : h;
    const at = (t: number): number => (isRow ? line * w + t : t * w + index);
    this.depth++;

    const clue = isRow ? this.rows[index] : this.cols[index];
    const m = clue.length;
    if (total > 1 && total <= ENUM_MAX) {
      const cells = this.cells;
      const list = new Int32Array(n * total);
      const tail = new Int32Array(m + 1);
      for (let j = m - 1; j >= 0; j--) tail[j] = clue[j] + (j < m - 1 ? tail[j + 1] + 1 : 0);
      const row = new Int32Array(n);
      const starts = new Int32Array(m + 1);
      let count = 0;
      const walk = (j: number, pos: number): void => {
        if (count >= total) return;
        if (j === m) {
          for (let t = pos; t < n; t++) if (cells[at(t)] === F) return;
          row.fill(0);
          for (let b = 0; b < m; b++) for (let t = starts[b]!; t < starts[b]! + clue[b]!; t++) row[t] = 1;
          list.set(row, count * n);
          count++;
          return;
        }
        const L = clue[j]!;
        const last = n - L - tail[j + 1]!;
        for (let s = pos; s <= last; s++) {
          if (count >= total) return;
          if (s > pos && cells[at(s - 1)] === F) break;
          let fits = true;
          for (let t = s; t < s + L; t++) if (cells[at(t)] === E) { fits = false; break; }
          if (!fits) continue;
          if (s + L < n && cells[at(s + L)] === F) continue; // the gap after the block must be free
          if (j === m - 1 && s + L < n) {
            let bad = false;
            for (let t = s + L; t < n; t++) if (cells[at(t)] === F) { bad = true; break; }
            if (bad) continue;
          }
          starts[j] = s;
          walk(j + 1, s + L + 1);
        }
      };
      walk(0, 0);
      for (let k = 0; k < count; k++) {
        const mark = this.trailLen;
        let moved = false;
        for (let t = 0; t < n; t++) {
          const idx = at(t);
          if (this.cells[idx] !== U) continue;
          this.mark(idx, list[k * n + t] === 1 ? F : E);
          moved = true;
        }
        this.budgetLeft -= n >> 3;
        if (!moved) { this.undo(mark); continue; }
        if (isRow) { for (let t = 0; t < n; t++) this.push(h + t); }
        else { for (let t = 0; t < n; t++) this.push(t); }
        if (this.dfs()) { this.depth--; return true; }
        this.undo(mark);
        if (this.budgetLeft <= 0) break;
      }
      this.depth--;
      return false;
    }

    const enc = this.bestCell[line];
    if (enc < 0) { this.depth--; return false; }
    const idx = enc >> 1;
    const first = (enc & 1) === 0 ? F : E;
    const second = first === F ? E : F;
    const rl = (idx / w) | 0;
    const cl = h + (idx % w);
    for (let k = 0; k < 2; k++) {
      const mark = this.trailLen;
      this.mark(idx, k === 0 ? first : second);
      this.push(rl);
      this.push(cl);
      if (this.dfs()) { this.depth--; return true; }
      this.undo(mark);
      if (this.budgetLeft <= 0) break;
    }
    this.depth--;
    return false;
  }

  /** Every row and column clue satisfied by the current cells. */
  verify(): boolean {
    const w = this.w, h = this.h;
    const cells = this.cells;
    for (let y = 0; y < h; y++) {
      const got: number[] = [];
      let run = 0;
      for (let x = 0; x < w; x++) {
        if (cells[y * w + x] === F) run++;
        else if (run > 0) { got.push(run); run = 0; }
      }
      if (run > 0) got.push(run);
      const want = this.rows[y]!;
      if (got.length !== want.length || got.some((v, i) => v !== want[i])) {
        return false;
      }
    }
    for (let x = 0; x < w; x++) {
      const got: number[] = [];
      let run = 0;
      for (let y = 0; y < h; y++) {
        if (cells[y * w + x] === F) run++;
        else if (run > 0) { got.push(run); run = 0; }
      }
      if (run > 0) got.push(run);
      const want = this.cols[x]!;
      if (got.length !== want.length || got.some((v, i) => v !== want[i])) {
        return false;
      }
    }
    return true;
  }

  gridText(): string {
    const w = this.w, h = this.h;
    const out: string[] = [];
    for (let y = 0; y < h; y++) {
      let s = '';
      for (let x = 0; x < w; x++) s += this.cells[y * w + x] === F ? '#' : '.';
      out.push(s);
    }
    return out.join('\n') + '\n';
  }
}

function main(): void {
  const ids = readdirSync(IN_DIR).filter((d) => !d.startsWith('.')).sort();
  for (const id of ids) {
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    let puzzle: Puzzle | null = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
    } catch { puzzle = null; }
    if (puzzle === null) { writeFileSync(join(OUT_DIR, id, 'solution.txt'), ''); continue; }
    const board = new Board(puzzle, WORK_BUDGET);
    board.begin();
    let ok = false;
    try { ok = board.dfs(); } catch { ok = false; }
    if (ok && !board.verify()) { console.error('UNVERIFIED'); ok = false; }
    let text: string;
    if (ok) {
      text = board.gridText();
    } else {
      // deterministic fallback: propagation alone, same bytes on every run
      const plain = new Board(puzzle, WORK_BUDGET);
      plain.begin();
      try { plain.propagate(); } catch { /* leave unknown as empty */ }
      text = plain.gridText();
    }
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), text);
  }
}

main();
