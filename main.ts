// nonogram solver
//
// A line solver counts every placement its clue allows under the cells already decided, with two
// exact DP tables, so a cell covered by no placement is empty and one covered by all is filled.
// Rows and columns are swept until the board stops changing.
//
// Probing comes next: a cell is tried filled (and then empty) and the lines are swept; if one
// trial kills the clue set the other value is proved, which pins cells no single line settles.
// The passes repeat while they keep pinning.
//
// What is left goes to a depth-first search over moves. The line with the fewest placements per
// unknown cell is picked, and its moves are either each of its placements whole (when it has
// few) or the one cell its placements disagree on most; the search holds its own stack, so no
// recursion depth can fail it. Every line solve is counted, and the count, not the clock, cuts
// the search, so two runs on the same set write the same bytes. The budget is one pool for the
// whole set, shared out as the instances are reached, which keeps the hardest puzzle from
// eating the wall on its own.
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
const WORK_POOL = 700000;   // line solves for the whole set: the cut is work, never the clock
const WORK_CAP = 140000;    // and no single instance may take more than this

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
  pinned = 0;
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
    const B = this.budgetLeft;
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
    void B;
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
  maxDepth = 0;

  /**
   * Probing: try the opposite of a cell and see whether the clue set dies. A death proves the
   * cell, so probing pins cells that no single line can. One pass over the unknown cells is
   * enough for the puzzles this generator draws, and the count of line solves bounds it.
   */
  probePass(): boolean {
    const w = this.w, h = this.h;
    const cells = this.cells;
    const n = w * h;
    const before = this.pinned;
    for (let idx = 0; idx < n; idx++) {
      if (cells[idx] !== U) continue;
      if (this.budgetLeft <= 0) return true;
      const mark = this.trailLen;
      const trial = cells[idx] === U ? F : E;
      this.mark(idx, trial);
      this.push((idx / w) | 0);
      this.push(h + (idx % w));
      const alive = this.propagate();
      const writes = this.trailLen - mark;
      this.undo(mark);
      if (!alive) {
        const opposite = trial === F ? E : F;
        this.mark(idx, opposite);
        this.push((idx / w) | 0);
        this.push(h + (idx % w));
        if (!this.propagate()) return false;
        this.pinned++;
      }
    }
    return true;
  }

  /** Tick a cell and queue both of its lines. */
  private play(idx: number, v: number): void {
    this.mark(idx, v);
    this.push((idx / this.w) | 0);
    this.push(this.h + (idx % this.w));
  }

  /**
   * The moves a line offers: each placement whole when the line has few, else the one cell
   * its placements disagree on most. A move is a flat list of cell index and value pairs,
   * ending in -1, so the search holds it without recursion.
   */
  private movesFor(line: number): Int32Array {
    const w = this.w, h = this.h;
    const isRow = line < h;
    const index = isRow ? line : line - h;
    const n = isRow ? w : h;
    const clue = isRow ? this.rows[index]! : this.cols[index]!;
    const m = clue.length;
    const cells = this.cells;
    const at = (t: number): number => (isRow ? line * w + t : t * w + index);
    const total = this.total[line]!;

    if (total > 1 && total <= ENUM_MAX) {
      const tail = new Int32Array(m + 1);
      for (let j = m - 1; j >= 0; j--) tail[j] = clue[j]! + (j < m - 1 ? tail[j + 1]! + 1 : 0);
      const starts = new Int32Array(m + 1);
      const flat: number[] = [];
      let count = 0;
      const walk = (j: number, pos: number): void => {
        if (count >= total) return;
        if (j === m) {
          for (let t = pos; t < n; t++) if (cells[at(t)] === F) return;
          let wrote = false;
          for (let b = 0; b < m; b++) {
            const from = starts[b]!;
            for (let t = from; t < from + clue[b]!; t++) {
              const idx = at(t);
              if (cells[idx] === U) { flat.push(idx, F); wrote = true; }
            }
          }
          if (wrote) { flat.push(-1, -1); count++; }
          return;
        }
        const L = clue[j]!;
        const last = n - L - tail[j + 1]!;
        for (let p = pos; p <= last; p++) {
          if (count >= total) return;
          if (p > pos && cells[at(p - 1)] === F) break;
          let fits = true;
          for (let t = p; t < p + L; t++) if (cells[at(t)] === E) { fits = false; break; }
          if (!fits) continue;
          if (p + L < n && cells[at(p + L)] === F) continue;
          if (j === m - 1 && p + L < n) {
            let bad = false;
            for (let t = p + L; t < n; t++) if (cells[at(t)] === F) { bad = true; break; }
            if (bad) continue;
          }
          starts[j] = p;
          walk(j + 1, p + L + 1);
        }
      };
      walk(0, 0);
      return Int32Array.from(flat);
    }

    const enc = this.bestCell[line]!;
    if (enc < 0) return new Int32Array(0);
    const idx = enc >> 1;
    const first = (enc & 1) === 0 ? F : E;
    const second = first === F ? E : F;
    return Int32Array.from([idx, first, -1, -1, idx, second, -1, -1]);
  }

  /** Play the move that starts at a position of a flat move list. */
  private applyAt(list: Int32Array, at: number): void {
    for (let k = at; k < list.length - 1; k += 2) {
      const idx = list[k]!;
      if (idx < 0) break;
      this.play(idx, list[k + 1]!);
    }
  }

  /**
   * Depth-first search over those moves, an explicit stack instead of recursion: each frame
   * holds the trail length it began with and how far into its moves it has got. The cut is a
   * count of line solves, so the same set always writes the same bytes.
   */
  search(): boolean {
    if (!this.propagate()) return false;
    const marks: number[] = [];
    const lists: Int32Array[] = [];
    const heads: number[] = [];
    for (;;) {
      if (this.budgetLeft <= 0) return false;
      if (this.solved()) return this.verify();
      let descended = false;
      const line = this.tightestLine();
      if (line >= 0) {
        const moves = this.movesFor(line);
        if (moves.length > 0) {
          marks.push(this.trailLen);
          lists.push(moves);
          heads.push(0);
          this.applyAt(moves, 0);
          if (this.propagate()) descended = true;
        }
      }
      if (descended) continue;
      let moved = false;
      while (marks.length > 0) {
        const top = marks.length - 1;
        this.undo(marks[top]!);
        const list = lists[top]!;
        const head = heads[top]!;
        if (head < list.length) {
          heads[top] = head + 4;
          this.applyAt(list, head);
          if (this.propagate()) { moved = true; break; }
        } else {
          marks.pop(); lists.pop(); heads.pop();
        }
      }
      if (!moved) return false;
    }
  }

  verify(): boolean {
    const w = this.w, h = this.h;
    const cells = this.cells;
    const clueOf = (get: (t: number) => number): number[] => {
      const out: number[] = [];
      let run = 0;
      for (let t = 0; t < 0; t++) void t;
      return out;
    };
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
        if (process.env.DBG) console.error('bad row', y, 'got', got.join(','), 'want', want.join(','));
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
        if (process.env.DBG) console.error('bad col', x, 'got', got.join(','), 'want', want.join(','));
        return false;
      }
    }
    void clueOf;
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
  let pool = WORK_POOL;
  for (let index = 0; index < ids.length; index++) {
    const id = ids[index]!;
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    let puzzle: Puzzle | null = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
    } catch { puzzle = null; }
    if (puzzle === null) { writeFileSync(join(OUT_DIR, id, 'solution.txt'), ''); continue; }
    const left = ids.length - index;
    const share = Math.min(WORK_CAP, Math.floor(pool / Math.max(1, left)));
    const board = new Board(puzzle, share);
    board.begin();
    let ok = false;
    try {
      let again = true;
      let rounds = 0;
      while (again && rounds < Number(process.env.PR || 6)) {
        const before = board.pinned;
        if (!board.probePass()) { again = false; break; }
        rounds++;
        again = board.pinned > before;
        if (process.env.VP) console.error(id, 'pass', rounds, 'pinned', board.pinned, 'work', share - board.budgetLeft);
      }
      ok = board.search();
      if (process.env.VP) console.error(id, 'after probe', board.pinned, 'nodes ok', ok);
    } catch { ok = false; }
    if (ok && !board.verify()) { console.error('UNVERIFIED'); ok = false; }
    let text: string;
    if (ok) {
      text = board.gridText();
    } else {
      // deterministic fallback: propagation alone, same bytes on every run
      const plain = new Board(puzzle, 0);
      plain.begin();
      try { plain.propagate(); } catch { /* leave unknown as empty */ }
      text = plain.gridText();
    }
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), text);
    pool -= share - board.budgetLeft;
    if (process.env.VERBOSE) {
      console.error(`${id} ok=${ok} used=${share - board.budgetLeft}`);
    }
  }
}

main();
