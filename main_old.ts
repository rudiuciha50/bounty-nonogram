// nonogram solver: one program answers every instance of a drawn set.
//
// Stages so far:
//   1. the puzzle reader and the line engine: a two-pass state graph over (cell, block, after-block)
//      answers which cells a line's clue forces filled and which it forces empty, never listing
//      placements;
//   2. propagation: every row and column is reduced to a fixed point, and a work queue re-examines
//      only the lines that touch cells another line just decided;
//   3. search: when propagation stalls, the most constrained line is branched on, with propagation
//      after each guess and the trail unwound on failure;
//   4. the line engine and propagation now run on buffers allocated once per board, a line's undecided
//      count is kept as it changes, and a decided line is checked by comparing its clue instead of
//      running the graph again.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** Cell marks: 0 unknown, 1 filled, 2 empty. */
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
};

/** puzzle.txt: "<width> <height>", then a line a row, then a line a column; "0" is an empty line. */
function parsePuzzle(text: string): Puzzle {
  const rows = text.split('\n');
  let p = 0;
  while (p < rows.length && rows[p]!.trim() === '') p++;
  const head = rows[p++]!.trim().split(/\s+/).map(Number);
  const w = head[0]!;
  const h = head[1]!;
  const readClue = (): number[] => {
    const t = rows[p++]!.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let y = 0; y < h; y++) rowClues.push(readClue());
  const colClues: number[][] = [];
  for (let x = 0; x < w; x++) colClues.push(readClue());
  return { width: w, height: h, rowClues, colClues };
}

/** The clue a run of filled flags has, for checking a decided line. */
function clueOfRun(flags: Uint8Array, n: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (flags[i] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * Buffers one board's line passes share. Allocated once at the board's longest line and widest clue,
 * so a pass allocates nothing.
 */
class LineWorks {
  readonly maxN: number;
  readonly maxStride: number;
  readonly empties: Int32Array;
  readonly fwd: Uint8Array;
  readonly back: Uint8Array;
  readonly mayFill: Uint8Array;
  readonly mayEmpty: Uint8Array;
  readonly diff: Int16Array;
  readonly countMemo: Float64Array;

  constructor(maxN: number, maxBlocks: number) {
    this.maxN = maxN;
    this.maxStride = (maxBlocks + 1) * 2;
    this.empties = new Int32Array(maxN + 1);
    this.fwd = new Uint8Array((maxN + 1) * this.maxStride);
    this.back = new Uint8Array((maxN + 1) * this.maxStride);
    this.mayFill = new Uint8Array(maxN);
    this.mayEmpty = new Uint8Array(maxN);
    this.diff = new Int16Array(maxN + 2);
    this.countMemo = new Float64Array((maxN + 1) * (maxBlocks + 1));
  }
}

/**
 * One line's deduction. `cells` holds the line's marks in reading order, `n` how many of them the line
 * has (a caller reuses one buffer across lines of different lengths), `blocks` its clue; the answer is
 * written into `outFill`/`outEmpty` (one flag per cell). Returns false when no placement agrees with
 * the marks, which means the caller's grid is already contradictory.
 */
function lineDeduce(blocks: number[], cells: Uint8Array, n: number, w: LineWorks, outFill: Uint8Array, outEmpty: Uint8Array): boolean {
  const m = blocks.length;
  outFill.fill(0, 0, n);
  outEmpty.fill(0, 0, n);
  let need = m - 1;
  for (let j = 0; j < m; j++) need += blocks[j]!;
  if (need > n) return false;

  // empties[i] counts cells marked EMPTY in cells[0..i), so a block's span is checked in one step.
  const empties = w.empties;
  empties[0] = 0;
  for (let i = 0; i < n; i++) empties[i + 1] = empties[i]! + (cells[i] === EMPTY ? 1 : 0);
  const spanClear = (s: number, len: number): boolean => empties[s + len] === empties[s];

  // A state is (cell, blocks placed, justAfterBlock): after a block the next cell must be a gap, so
  // two blocks never touch.
  const stride = (m + 1) * 2;
  const idx = (i: number, j: number, after: number): number => i * stride + j * 2 + after;
  const used = (n + 1) * stride;
  const fwd = w.fwd;
  const back = w.back;
  fwd.fill(0, 0, used);
  back.fill(0, 0, used);
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= m; j++) {
      for (let after = 0; after < 2; after++) {
        if (!fwd[idx(i, j, after)]) continue;
        if (cells[i] !== FILLED) fwd[idx(i + 1, j, 0)] = 1;
        if (!after && j < m) {
          const len = blocks[j]!;
          const end = i + len;
          if (end > n || !spanClear(i, len)) continue;
          if (end === n) {
            if (j + 1 === m) fwd[idx(n, m, 0)] = 1;
          } else if (cells[end] !== FILLED) {
            fwd[idx(end, j + 1, 1)] = 1;
          }
        }
      }
    }
  }
  if (!fwd[idx(n, m, 0)]) return false;

  back[idx(n, m, 0)] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      for (let after = 0; after < 2; after++) {
        if (i === n && j === m && after === 0) continue;
        let can = false;
        if (i < n && cells[i] !== FILLED && back[idx(i + 1, j, 0)]) can = true;
        if (!can && !after && j < m) {
          const len = blocks[j]!;
          const end = i + len;
          if (end <= n && spanClear(i, len)) {
            if (end === n) can = j + 1 === m;
            else if (cells[end] !== FILLED && back[idx(end, j + 1, 1)]) can = true;
          }
        }
        if (can) back[idx(i, j, after)] = 1;
      }
    }
  }

  // A cell can stay empty when a full path leaves it as a gap.
  const mayEmpty = w.mayEmpty;
  const mayFill = w.mayFill;
  mayEmpty.fill(0, 0, n);
  mayFill.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) continue;
    for (let j = 0; j <= m; j++) {
      let hit = false;
      for (let after = 0; after < 2; after++) if (fwd[idx(i, j, after)] && back[idx(i + 1, j, 0)]) { hit = true; break; }
      if (hit) { mayEmpty[i] = 1; break; }
    }
  }
  // A cell can be filled when a full path lays a block over it; each block's legal starts go into a
  // difference array, so the union over blocks costs one sweep.
  const diff = w.diff;
  diff.fill(0, 0, n + 2);
  for (let j = 0; j < m; j++) {
    const len = blocks[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (!fwd[idx(s, j, 0)] || !spanClear(s, len)) continue;
      const end = s + len;
      let ok: boolean;
      if (end === n) ok = j + 1 === m;
      else ok = cells[end] !== FILLED && back[idx(end, j + 1, 1)] === 1;
      if (ok) { diff[s]!++; diff[end]!--; }
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i]!;
    if (run > 0) mayFill[i] = 1;
  }
  // The two answers are each other's complement: a cell no placement fills is empty in every one, and
  // a cell no placement leaves empty is filled in every one.
  for (let i = 0; i < n; i++) {
    outFill[i] = mayEmpty[i] ? 0 : 1;
    outEmpty[i] = mayFill[i] ? 0 : 1;
  }
  return true;
}

/**
 * The placements of one line under its marks. F counts the ways to lay the earlier blocks before a
 * cell, G the ways to lay the later ones from a cell on, so one placement weighs F x G: one sweep sums
 * those weights per cell and gives each cell its fill count and the line its total, in one pass.
 */
class LineCounts {
  readonly f: Float64Array;
  readonly g: Float64Array;
  readonly diff: Float64Array;
  readonly cover: Float64Array;

  constructor(maxN: number, maxBlocks: number) {
    const stride = maxBlocks + 1;
    this.f = new Float64Array((maxN + 1) * stride);
    this.g = new Float64Array((maxN + 1) * stride);
    this.diff = new Float64Array(maxN + 2);
    this.cover = new Float64Array(maxN);
  }

  /** Count the placements and each cell's fill count; returns the count (0 when none fit). */
  run(blocks: number[], cells: Uint8Array, n: number): number {
    const m = blocks.length;
    const stride = m + 1;
    const g = this.g;
    const used = (n + 1) * stride;
    g.fill(-1, 0, used);
    // spanClear is inlined as a scan: short spans, no allocation.
    const G = (i0: number, j0: number): number => {
      if (j0 === m) {
        for (let q = i0; q < n; q++) if (cells[q] === FILLED) return 0;
        return 1;
      }
      if (i0 >= n) return 0;
      const key = i0 * stride + j0;
      const got = g[key]!;
      if (got >= 0) return got;
      let total = 0;
      if (cells[i0] !== FILLED) total += G(i0 + 1, j0);
      const len = blocks[j0]!;
      const end = i0 + len;
      if (end <= n) {
        let clear = true;
        for (let q = i0; q < end; q++) if (cells[q] === EMPTY) { clear = false; break; }
        if (clear) {
          if (end === n) { if (j0 + 1 === m) total += 1; }
          else if (cells[end] !== FILLED) total += G(end + 1, j0 + 1);
        }
      }
      g[key] = total;
      return total;
    };
    const total = G(0, 0);
    if (total === 0) return 0;

    const f = this.f;
    const diff = this.diff;
    f.fill(0, 0, used);
    diff.fill(0, 0, n + 1);
    f[0] = 1;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= m; j++) {
        const ways = f[i * stride + j]!;
        if (ways === 0) continue;
        if (cells[i] !== FILLED) f[(i + 1) * stride + j] = f[(i + 1) * stride + j]! + ways;
        if (j >= m) continue;
        const len = blocks[j]!;
        const end = i + len;
        if (end > n) continue;
        let clear = true;
        for (let q = i; q < end; q++) if (cells[q] === EMPTY) { clear = false; break; }
        if (!clear) continue;
        if (end < n && cells[end] === FILLED) continue;
        const right = j + 1 === m ? (end === n ? 1 : 0) : G(end + 1, j + 1);
        if (right === 0) continue;
        const pick = ways * right;
        diff[i] = diff[i]! + pick;
        diff[end] = diff[end]! - pick;
        if (end < n) f[(end + 1) * stride + (j + 1)] = f[(end + 1) * stride + (j + 1)]! + ways;
      }
    }
    let run = 0;
    for (let i = 0; i < n; i++) {
      run += diff[i]!;
      this.cover[i] = run;
    }
    return total;
  }
}

/**
 * One board: the grid, its clues, per-line undecided counts, and the buffers a line pass reuses. Line
 * index below `height` is a row, above it a column.
 */
class Board {
  readonly width: number;
  readonly height: number;
  readonly cells: Uint8Array;
  readonly rowClues: number[][];
  readonly colClues: number[][];
  readonly lineCount: number;
  readonly work: LineWorks;
  /** Unknown cells left on each line, kept as cells are decided. */
  readonly open: Int32Array;
  /** A counter per line, raised whenever a cell on it changes, so a line pass can be skipped. */
  readonly ver: Int32Array;
  /** The version each line had at its last pass that changed nothing (a line at rest). */
  readonly settled: Int32Array;
  private readonly scratch: Uint8Array;
  private readonly outFill: Uint8Array;
  private readonly outEmpty: Uint8Array;
  /** Every write pushes (position, previous value) here, so a search can unwind it. */
  readonly trail: number[];
  /** The positions one line pass decided, for the queue to know which crossing lines to re-examine. */
  readonly changed: number[] = [];

  constructor(puzzle: Puzzle, trail?: number[]) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rowClues = puzzle.rowClues;
    this.colClues = puzzle.colClues;
    this.lineCount = puzzle.height + puzzle.width;
    this.cells = new Uint8Array(puzzle.width * puzzle.height);
    let maxBlocks = 1;
    for (const c of puzzle.rowClues) if (c.length > maxBlocks) maxBlocks = c.length;
    for (const c of puzzle.colClues) if (c.length > maxBlocks) maxBlocks = c.length;
    const longest = puzzle.width > puzzle.height ? puzzle.width : puzzle.height;
    this.work = new LineWorks(longest, maxBlocks);
    this.scratch = new Uint8Array(longest);
    this.outFill = new Uint8Array(longest);
    this.outEmpty = new Uint8Array(longest);
    this.open = new Int32Array(this.lineCount);
    for (let y = 0; y < puzzle.height; y++) this.open[y] = puzzle.width;
    for (let x = 0; x < puzzle.width; x++) this.open[puzzle.height + x] = puzzle.height;
    this.ver = new Int32Array(this.lineCount);
    this.settled = new Int32Array(this.lineCount).fill(-1);
    this.trail = trail ?? [];
  }

  clueOf(line: number): number[] {
    return line < this.height ? this.rowClues[line]! : this.colClues[line - this.height]!;
  }

  /** The length of a line: a row's is the width, a column's the height. */
  lengthOf(line: number): number {
    return line < this.height ? this.width : this.height;
  }

  /** Gather a line's marks into the shared scratch buffer. */
  gather(line: number): void {
    const { width, height, cells } = this;
    const len = this.lengthOf(line);
    if (line < height) {
      const base = line * width;
      for (let x = 0; x < len; x++) this.scratch[x] = cells[base + x]!;
    } else {
      const c = line - height;
      for (let y = 0; y < len; y++) this.scratch[y] = cells[y * width + c]!;
    }
  }

  scratchView(): Uint8Array {
    return this.scratch;
  }

  /** The grid position of cell `i` of a line. */
  posOf(line: number, i: number): number {
    return line < this.height ? line * this.width + i : i * this.width + (line - this.height);
  }

  /** Write a cell, keeping the lines' undecided counts and versions true; `trail` records the undo. */
  private write(pos: number, value: number, trail: boolean): void {
    const before = this.cells[pos]!;
    if (before === value) return;
    if (trail) this.trail.push(pos, before);
    this.cells[pos] = value;
    const y = (pos / this.width) | 0;
    const x = pos - y * this.width;
    this.ver[y] = this.ver[y]! + 1;
    this.ver[this.height + x] = this.ver[this.height + x]! + 1;
    if (before === UNKNOWN) {
      this.open[y] = this.open[y]! - 1;
      this.open[this.height + x] = this.open[this.height + x]! - 1;
    } else if (value === UNKNOWN) {
      this.open[y] = this.open[y]! + 1;
      this.open[this.height + x] = this.open[this.height + x]! + 1;
    }
  }

  markAt(pos: number, value: number): void {
    this.write(pos, value, true);
  }

  /** Put a cell back while unwinding: the trail already holds this write, so it is not recorded again. */
  restore(pos: number, value: number): void {
    this.write(pos, value, false);
  }

  /**
   * Reduce one line. Returns the number of cells decided (0 when the line said nothing new), or -1
   * when the line has no placement left.
   */
  reduceLine(line: number): number {
    const len = this.lengthOf(line);
    const v = this.ver[line]!;
    // A line whose marks have not moved since its last pass cannot say anything new.
    if (this.settled[line] === v) return 0;
    this.gather(line);
    const cells = this.scratch;
    const clue = this.clueOf(line);
    // A decided line is still checked, but by comparing its clue: no graph needed.
    if (this.open[line] === 0) {
      if (!sameClue(clueOfRun(cells, len), clue)) return -1;
      this.settled[line] = v;
      return 0;
    }
    if (!lineDeduce(clue, cells, len, this.work, this.outFill, this.outEmpty)) return -1;
    this.changed.length = 0;
    for (let i = 0; i < len; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const m = this.outFill[i] ? FILLED : this.outEmpty[i] ? EMPTY : UNKNOWN;
      if (m !== UNKNOWN) {
        const pos = this.posOf(line, i);
        this.markAt(pos, m);
        this.changed.push(pos);
      }
    }
    if (this.changed.length === 0) this.settled[line] = v;
    return this.changed.length;
  }

  countUnknown(): number {
    let u = 0;
    for (const v of this.cells) if (v === UNKNOWN) u++;
    return u;
  }

  /** True when the grid satisfies every clue (a safety net before an answer is written). */
  verified(): boolean {
    const { width, height, cells, rowClues, colClues } = this;
    for (let y = 0; y < height; y++) {
      const base = y * width;
      for (let x = 0; x < width; x++) this.scratch[x] = cells[base + x]!;
      if (!sameClue(clueOfRun(this.scratch, width), rowClues[y]!)) return false;
    }
    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) this.scratch[y] = cells[y * width + x]!;
      if (!sameClue(clueOfRun(this.scratch, height), colClues[x]!)) return false;
    }
    return true;
  }
}

/**
 * Propagation to a fixed point with a work queue: a line is queued when it may have something new to
 * say, and deciding cells queues the crossing lines only.
 */
function propagate(board: Board, queue: number[], queued: Uint8Array): boolean {
  const { width, height } = board;
  const nLines = board.lineCount;
  queued.fill(0, 0, nLines);
  queue.length = 0;
  const push = (line: number): void => {
    if (queued[line]) return;
    queued[line] = 1;
    queue.push(line);
  };
  for (let line = 0; line < nLines; line++) push(line);
  let head = 0;
  // Every cell only ever moves from unknown to a mark, so this loop ends on its own.
  while (head < queue.length) {
    const line = queue[head++]!;
    queued[line] = 0;
    const changed = board.reduceLine(line);
    if (changed < 0) return false;
    if (changed === 0) continue;
    // Only the lines that cross a cell this pass decided can have something new to say.
    const touched = board.changed;
    for (let t = 0; t < touched.length; t++) {
      const pos = touched[t]!;
      const y = (pos / width) | 0;
      const x = pos - y * width;
      push(y);
      push(height + x);
    }
  }
  return true;
}

/** A working board plus the search over it. */
class Search {
  readonly board: Board;
  private readonly queue: number[] = [];
  private readonly queued: Uint8Array;
  private readonly counts: LineCounts;
  private readonly pcount: Float64Array;
  private readonly pver: Int32Array;
  private readonly starts: number[];
  private readonly fillBuf: Uint8Array;
  /** Nodes visited, the work measure the budget counts (never the clock). */
  work = 0;
  readonly workBudget: number;

  constructor(puzzle: Puzzle, workBudget: number) {
    this.board = new Board(puzzle, []);
    this.queued = new Uint8Array(this.board.lineCount);
    let maxBlocks = 1;
    for (const c of puzzle.rowClues) if (c.length > maxBlocks) maxBlocks = c.length;
    for (const c of puzzle.colClues) if (c.length > maxBlocks) maxBlocks = c.length;
    const longest = puzzle.width > puzzle.height ? puzzle.width : puzzle.height;
    this.counts = new LineCounts(longest, maxBlocks);
    this.pcount = new Float64Array(this.board.lineCount);
    this.pver = new Int32Array(this.board.lineCount).fill(-1);
    this.starts = new Array<number>(maxBlocks).fill(0);
    this.fillBuf = new Uint8Array(longest);
    this.workBudget = workBudget;
  }

  undoTo(mark: number): void {
    const trail = this.board.trail;
    while (trail.length > mark) {
      const v = trail.pop()!;
      const pos = trail.pop()!;
      this.board.restore(pos, v);
    }
  }

  trailMark(): number {
    return this.board.trail.length;
  }

  /** A line's placement count under its current marks, cached by the line's version. */
  private countOf(line: number): number {
    const v = this.board.ver[line]!;
    if (this.pver[line] === v) return this.pcount[line]!;
    this.board.gather(line);
    const total = this.counts.run(this.board.clueOf(line), this.board.scratchView(), this.board.lengthOf(line));
    this.pver[line] = v;
    this.pcount[line] = total;
    return total;
  }

  /** Mark every cell of a line to one placement, taken from `starts`. */
  private applyPlacement(line: number, blocks: number[], starts: number[], len: number): void {
    const fill = this.fillBuf;
    fill.fill(0, 0, len);
    for (let j = 0; j < blocks.length; j++) {
      const s = starts[j]!;
      for (let q = s; q < s + blocks[j]!; q++) fill[q] = 1;
    }
    for (let i = 0; i < len; i++) this.board.markAt(this.board.posOf(line, i), fill[i] ? FILLED : EMPTY);
  }

  /**
   * The line to branch on: the one with the fewest placements under its marks. A line with one
   * placement is settled without a guess, and a line with a handful costs a handful of nodes, so this
   * ordering makes every branch as narrow as the grid allows.
   */
  private pickLine(): number {
    const board = this.board;
    let best = -1;
    let bestCount = Infinity;
    let bestOpen = 0;
    for (let line = 0; line < board.lineCount; line++) {
      const open = board.open[line]!;
      if (open === 0) continue;
      const total = this.countOf(line);
      if (total === 0) return line;
      if (total < bestCount) { best = line; bestCount = total; bestOpen = open; }
      else if (total === bestCount && open > bestOpen) { best = line; bestOpen = open; }
    }
    void bestOpen;
    return best;
  }

  /** Try each placement of a line, in order; returns true when one leads to a full grid. */
  private branchLine(line: number, blocks: number[], len: number, j: number, from: number): boolean {
    if (this.work > this.workBudget) return false;
    if (j === blocks.length) {
      const cells = this.board.scratchView();
      for (let q = from; q < len; q++) if (cells[q] === FILLED) return false;
      const mark = this.trailMark();
      this.applyPlacement(line, blocks, this.starts, len);
      this.work++;
      if (propagate(this.board, this.queue, this.queued) && this.dfs()) return true;
      this.undoTo(mark);
      return false;
    }
    const cells = this.board.scratchView();
    const lenB = blocks[j]!;
    let tailNeed = 0;
    for (let t = j + 1; t < blocks.length; t++) tailNeed += blocks[t]! + 1;
    const last = len - lenB - tailNeed;
    for (let s = from; s <= last; s++) {
      let ok = true;
      for (let q = s; q < s + lenB; q++) if (cells[q] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (s + lenB < len && cells[s + lenB] === FILLED) continue;
      this.starts[j] = s;
      if (this.branchLine(line, blocks, len, j + 1, s + lenB + 1)) return true;
      if (this.work > this.workBudget) return false;
    }
    return false;
  }

  /** Branch on one cell of a line, the value that splits its placements most evenly first. */
  private branchCell(line: number, total: number): boolean {
    const board = this.board;
    const len = board.lengthOf(line);
    board.gather(line);
    const cells = board.scratchView();
    const cover = this.counts.cover;
    let pick = -1;
    let bestSkew = 2;
    for (let i = 0; i < len; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const skew = Math.abs(cover[i]! / total - 0.5);
      if (skew < bestSkew) { bestSkew = skew; pick = i; }
    }
    if (pick < 0) return false;
    const first = cover[pick]! * 2 >= total ? FILLED : EMPTY;
    const second = first === FILLED ? EMPTY : FILLED;
    const pos = board.posOf(line, pick);
    for (const value of [first, second]) {
      const mark = this.trailMark();
      board.markAt(pos, value);
      this.work++;
      if (propagate(this.board, this.queue, this.queued) && this.dfs()) return true;
      this.undoTo(mark);
      if (this.work > this.workBudget) return false;
    }
    return false;
  }

  /** Depth-first search; returns true when every cell is decided and the board is consistent. */
  private dfs(): boolean {
    if (this.work > this.workBudget) return false;
    const board = this.board;
    const line = this.pickLine();
    if (line < 0) return true;
    if (board.open[line] === 0) return this.dfs();
    const total = this.countOf(line);
    if (total === 0) return false;
    const blocks = board.clueOf(line);
    const len = board.lengthOf(line);
    // A line with one placement is not a choice at all: take it.
    if (total === 1) {
      board.gather(line);
      const cells = board.scratchView();
      const starts: number[] = [];
      let from = 0;
      for (const b of blocks) {
        while (from + b <= len && (cells[from] === EMPTY || (from + b < len && cells[from + b] === FILLED))) from++;
        starts.push(from);
        from += b + 1;
      }
      const mark = this.trailMark();
      this.applyPlacement(line, blocks, starts, len);
      this.work++;
      if (propagate(this.board, this.queue, this.queued) && this.dfs()) return true;
      this.undoTo(mark);
      return false;
    }
    // A line with few placements is settled by trying each; many are split by a cell.
    if (total <= 8) {
      board.gather(line);
      return this.branchLine(line, blocks, len, 0, 0);
    }
    return this.branchCell(line, total);
  }

  /** Propagate from scratch, then search if the puzzle needs it. */
  run(): boolean {
    if (!propagate(this.board, this.queue, this.queued)) return false;
    if (this.board.countUnknown() === 0) return true;
    return this.dfs();
  }
}

/** Grid to the answer text: '#' filled, '.' anything else, one line a row. */
function gridText(board: Board): string {
  const { width, height, cells } = board;
  const rows: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += cells[y * width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(IN_DIR).filter((d) => !d.startsWith('.')).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
    // Work, not the clock: the budget is a count of nodes, so two runs agree.
    const search = new Search(puzzle, 20_000_000);
    let board: Board;
    try {
      if (search.run()) board = search.board;
      else board = fallback(puzzle, search);
    } catch {
      board = fallback(puzzle, search);
    }
    if (!board.verified()) board = fallback(puzzle, search);
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), gridText(board));
  }
}

/** The grid propagation alone leaves, when the search did not finish: the same text every run. */
function fallback(puzzle: Puzzle, search: Search): Board {
  let board = search.board;
  if (board.verified()) return board;
  const plain = new Search(puzzle, 0);
  const queue: number[] = [];
  const queued = new Uint8Array(plain.board.lineCount);
  propagate(plain.board, queue, queued);
  return plain.board;
}

main();
