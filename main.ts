// nonogram solver: one program answers every instance of a drawn set.
//
// Stages so far:
//   1. the puzzle reader and the line engine: a two-pass state graph over (cell, block, after-block)
//      answers which cells a line's clue forces filled and which it forces empty, never listing
//      placements;
//   2. propagation: every row and column is reduced to a fixed point, and a queue re-examines only the
//      lines that touch cells another line just decided;
//   3. search: when propagation stalls, a line with few consistent placements is chosen, a cell it is
//      biased on is picked, and the two answers are tried in order of how many placements allow them,
//      with propagation after each and the trail undone on failure.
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

/**
 * One line's deduction. `cells` holds the line's marks in reading order, `n` how many of them the line
 * has (a caller reuses one buffer across lines of different lengths), `blocks` its clue; the answer is
 * written into `outFill`/`outEmpty` (one flag per cell). Returns false when no placement agrees with
 * the marks, which means the caller's grid is already contradictory.
 */
function lineDeduce(blocks: number[], cells: Uint8Array, n: number, outFill: Uint8Array, outEmpty: Uint8Array): boolean {
  const m = blocks.length;
  outFill.fill(0, 0, n);
  outEmpty.fill(0, 0, n);
  let need = m - 1;
  for (let j = 0; j < m; j++) need += blocks[j]!;
  if (need > n) return false;

  // empties[i] counts cells marked EMPTY in cells[0..i), so a block's span is checked in one step.
  const empties = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) empties[i + 1] = empties[i]! + (cells[i] === EMPTY ? 1 : 0);
  const spanClear = (s: number, len: number): boolean => empties[s + len] === empties[s];

  // A state is (cell, blocks placed, justAfterBlock): after a block the next cell must be a gap, so
  // two blocks never touch.
  const stride = (m + 1) * 2;
  const idx = (i: number, j: number, after: number): number => i * stride + j * 2 + after;
  const fwd = new Uint8Array((n + 1) * stride);
  fwd[idx(0, 0, 0)] = 1;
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

  const back = new Uint8Array((n + 1) * stride);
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
  const mayEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) continue;
    for (let j = 0; j <= m; j++) {
      for (let after = 0; after < 2; after++) {
        if (fwd[idx(i, j, after)] && back[idx(i + 1, j, 0)]) { mayEmpty[i] = 1; j = m + 1; break; }
      }
    }
  }
  // A cell can be filled when a full path lays a block over it; each block's legal starts go into a
  // difference array, so the union over blocks costs one sweep.
  const diff = new Int16Array(n + 2);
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
  const mayFill = new Uint8Array(n);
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

/** How many placements the line has under its marks, saturating at `cap`. */
function countPlacements(blocks: number[], cells: Uint8Array, n: number, cap: number): number {
  const m = blocks.length;
  const stride = m + 1;
  const memo = new Float64Array((n + 1) * stride).fill(-1);
  const go = (i: number, j: number): number => {
    if (j === m) {
      for (let q = i; q < n; q++) if (cells[q] === FILLED) return 0;
      return 1;
    }
    if (i >= n) return 0;
    const key = i * stride + j;
    const got = memo[key]!;
    if (got >= 0) return got;
    let total = 0;
    if (cells[i] !== FILLED) total += go(i + 1, j);
    const len = blocks[j]!;
    const end = i + len;
    let fits = end <= n;
    for (let q = i; fits && q < end; q++) if (cells[q] === EMPTY) fits = false;
    if (fits && (end === n || cells[end] !== FILLED)) total += go(Math.min(end + 1, n), j + 1);
    if (total > cap) total = cap;
    memo[key] = total;
    return total;
  };
  return go(0, 0);
}

/**
 * One board: the grid, its clues, and the work buffers a line pass reuses. Line index below `height`
 * is a row, above it a column.
 */
class Board {
  readonly width: number;
  readonly height: number;
  readonly cells: Uint8Array;
  readonly rowClues: number[][];
  readonly colClues: number[][];
  private readonly scratch: Uint8Array;
  private readonly outFill: Uint8Array;
  private readonly outEmpty: Uint8Array;
  readonly lineCount: number;
  /** Every write pushes (position, previous value) here, so a search can unwind it. */
  private readonly trail: number[];

  constructor(puzzle: Puzzle, cells?: Uint8Array, trail?: number[]) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rowClues = puzzle.rowClues;
    this.colClues = puzzle.colClues;
    this.cells = cells ?? new Uint8Array(puzzle.width * puzzle.height);
    const longest = Math.max(puzzle.width, puzzle.height);
    this.scratch = new Uint8Array(longest);
    this.outFill = new Uint8Array(longest);
    this.outEmpty = new Uint8Array(longest);
    this.lineCount = puzzle.height + puzzle.width;
    this.trail = trail ?? [];
  }

  markAt(pos: number, value: number): void {
    this.trail.push(pos, this.cells[pos]!);
    this.cells[pos] = value;
  }

  clueOf(line: number): number[] {
    return line < this.height ? this.rowClues[line]! : this.colClues[line - this.height]!;
  }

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

  posOf(line: number, i: number): number {
    return line < this.height ? line * this.width + i : i * this.width + (line - this.height);
  }

  /**
   * Reduce one line. Returns the number of cells decided (0 when the line said nothing new), or -1
   * when the line has no placement left.
   */
  reduceLine(line: number): number {
    const len = this.lengthOf(line);
    this.gather(line);
    const cells = this.scratch;
    let open = 0;
    for (let i = 0; i < len; i++) if (cells[i] === UNKNOWN) open++;
    // A decided line is still checked: one that breaks its clue is a contradiction the caller must see.
    if (!lineDeduce(this.clueOf(line), cells, len, this.outFill, this.outEmpty)) return -1;
    if (open === 0) return 0;
    let changed = 0;
    for (let i = 0; i < len; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const v = this.outFill[i] ? FILLED : this.outEmpty[i] ? EMPTY : UNKNOWN;
      if (v !== UNKNOWN) { this.markAt(this.posOf(line, i), v); changed++; }
    }
    return changed;
  }

  countUnknown(): number {
    let u = 0;
    for (const v of this.cells) if (v === UNKNOWN) u++;
    return u;
  }
}

/**
 * Propagation to a fixed point with a work queue: a line is queued when it may have something new to
 * say, and deciding cells queues the crossing lines only.
 */
function propagate(board: Board): boolean {
  const { width, height } = board;
  const queue: number[] = [];
  const queued = new Uint8Array(board.lineCount);
  let head = 0;
  const push = (line: number): void => {
    if (queued[line]) return;
    queued[line] = 1;
    queue.push(line);
  };
  for (let line = 0; line < board.lineCount; line++) push(line);
  // Every cell only ever moves from unknown to a mark, so this loop ends on its own.
  while (head < queue.length) {
    const line = queue[head++]!;
    queued[line] = 0;
    const changed = board.reduceLine(line);
    if (changed < 0) return false;
    if (changed === 0) continue;
    if (line < height) for (let x = 0; x < width; x++) push(height + x);
    else {
      const c = line - height;
      for (let y = 0; y < height; y++) push(y);
    }
  }
  return true;
}

/** A working board plus the trail a search unwinds. */
class Search {
  readonly board: Board;
  private readonly trail: number[];
  /** Propagations performed, the work measure the budget counts (never the clock). */
  work = 0;
  readonly workBudget: number;

  constructor(puzzle: Puzzle, workBudget: number) {
    this.trail = [];
    this.board = new Board(puzzle, new Uint8Array(puzzle.width * puzzle.height), this.trail);
    this.workBudget = workBudget;
  }

  mark(pos: number, value: number): void {
    this.board.markAt(pos, value);
  }

  undoTo(mark: number): void {
    while (this.trail.length > mark) {
      const v = this.trail.pop()!;
      const pos = this.trail.pop()!;
      this.board.cells[pos] = v;
    }
  }

  /** Choose the line with the fewest placements; returns null when every line is decided. */
  private pickLine(): { line: number; count: number } | null {
    const board = this.board;
    let best: { line: number; count: number } | null = null;
    for (let line = 0; line < board.lineCount; line++) {
      const len = board.lengthOf(line);
      const cells = board.scratchView();
      board.gather(line);
      let open = 0;
      for (let i = 0; i < len; i++) if (cells[i] === UNKNOWN) open++;
      if (open === 0) continue;
      const cap = best === null ? 1 << 20 : Math.min(best.count, 1 << 20);
      const c = countPlacements(board.clueOf(line), cells, len, cap);
      if (c === 0) return { line, count: 0 };
      if (best === null || c < best.count) {
        best = { line, count: c };
        if (c <= 2) break;
      }
    }
    return best;
  }

  /**
   * Branching cell: of the chosen line's placements, take the cell whose filled share is furthest from
   * half. Sampling the placements bounds the cost on lines with millions of them.
   */
  private pickCell(line: number, sampleCap: number): { index: number; fillShare: number } | null {
    const board = this.board;
    const len = board.lengthOf(line);
    const cells = board.scratchView();
    board.gather(line);
    const blocks = board.clueOf(line);
    const m = blocks.length;
    const cover = new Int32Array(len);
    let seen = 0;
    const starts = new Int32Array(Math.max(1, m));
    // Cells still needed after block j, gaps included, so a start is only tried when it leaves room.
    const tail = new Int32Array(m + 1);
    for (let t = m - 1; t >= 0; t--) tail[t] = tail[t + 1]! + blocks[t]! + (t + 1 < m ? 1 : 0);
    const rec = (j: number, from: number): boolean => {
      if (seen >= sampleCap) return true;
      if (j === m) {
        for (let q = from; q < len; q++) if (cells[q] === FILLED) return false;
        for (let t = 0; t < m; t++) for (let q = starts[t]!; q < starts[t]! + blocks[t]!; q++) cover[q]!++;
        seen++;
        return seen >= sampleCap;
      }
      const blen = blocks[j]!;
      const last = len - tail[j]!;
      for (let s = from; s <= last; s++) {
        let ok = true;
        for (let q = s; q < s + blen; q++) if (cells[q] === EMPTY) { ok = false; break; }
        if (!ok) continue;
        if (s + blen < len && cells[s + blen] === FILLED) continue;
        starts[j] = s;
        if (rec(j + 1, s + blen + 1)) return true;
      }
      return false;
    };
    rec(0, 0);
    if (seen === 0) return null;
    let pick = -1;
    let pickScore = -1;
    for (let i = 0; i < len; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const share = cover[i]! / seen;
      const skew = Math.abs(share - 0.5);
      if (skew > pickScore) { pickScore = skew; pick = i; }
    }
    if (pick < 0) return null;
    return { index: pick, fillShare: cover[pick]! / seen };
  }

  /** Depth-first search; returns true when every cell is decided and the board is consistent. */
  private dfs(): boolean {
    if (this.work > this.workBudget) return false;
    const pick = this.pickLine();
    if (pick === null) return true;
    if (pick.count === 0) return false;
    const cell = this.pickCell(pick.line, 512);
    if (cell === null) return false;
    // Try the likelier value first: the one more of the sampled placements carries.
    const order = cell.fillShare >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const value of order) {
      const mark = this.trail.length;
      this.mark(this.board.posOf(pick.line, cell.index), value);
      this.work++;
      if (propagate(this.board) && this.dfs()) return true;
      this.undoTo(mark);
    }
    return false;
  }

  /** Propagate from scratch, then search if the puzzle needs it. */
  run(): boolean {
    if (!propagate(this.board)) return false;
    if (this.board.countUnknown() === 0) return true;
    return this.dfs();
  }

  /** True when the grid satisfies every clue (a safety net before an answer is written). */
  verified(): boolean {
    const { width, height, cells } = this.board;
    const clueOf = (filled: boolean[]): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const v of filled) { if (v) run++; else if (run) { out.push(run); run = 0; } }
      if (run) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < height; y++) {
      const row: boolean[] = [];
      for (let x = 0; x < width; x++) row.push(cells[y * width + x] === FILLED);
      if (!same(clueOf(row), this.board.rowClues[y]!)) return false;
    }
    for (let x = 0; x < width; x++) {
      const col: boolean[] = [];
      for (let y = 0; y < height; y++) col.push(cells[y * width + x] === FILLED);
      if (!same(clueOf(col), this.board.colClues[x]!)) return false;
    }
    return true;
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
    // Work, not the clock: the budget is a number of propagation steps, so two runs agree.
    const search = new Search(puzzle, 4_000_000);
    let board = search.board;
    try {
      search.run();
    } catch {
      // fall through: whatever the board holds is written, and an unsolved grid still answers
    }
    if (!search.verified()) {
      // The search failed or was cut off: fall back to the partial grid the propagation alone left.
      const plain = new Search(puzzle, 0);
      if (propagate(plain.board)) board = plain.board;
      else board = plain.board;
    }
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), gridText(board));
  }
}

main();
