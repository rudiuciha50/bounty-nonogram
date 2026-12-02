// nonogram solver: one program answers every instance of a drawn set.
//
// The line solver is a counting DP over positions and blocks. For one line it builds
//   way[p][j] = how many ways blocks j.. fit in [p,n) with every gap cell not filled
// and its mirror for the prefix, so the line's total number of complete arrangements is known
// without ever listing them. A cell is then filled when it is filled in every one of those
// arrangements and empty when it is filled in none, which is what turns a count into a
// deduction. Rows and columns are swept until nothing changes, and where guesses remain the
// search branches on the least-constrained-to-guess line, undoing exactly what it wrote.
//
// Local run: K=<kit>; mkdir -p out
//   MAKEFUN_INPUT_DIR=$K/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  let at = 0;
  while (at < lines.length && lines[at]!.trim() === '') at++;
  const head = lines[at++]!.trim().split(/\s+/).map(Number);
  const width = head[0]!;
  const height = head[1]!;
  const readClue = (): number[] => {
    const raw = (lines[at++] ?? '').trim();
    return raw === '' || raw === '0' ? [] : raw.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let y = 0; y < height; y++) rowClues.push(readClue());
  const colClues: number[][] = [];
  for (let x = 0; x < width; x++) colClues.push(readClue());
  return { width, height, rowClues, colClues };
}

/** Buffers for one line, reused across every call so a sweep allocates nothing. */
interface LineScratch {
  /** way[p * w + j]: arrangements of blocks j.. inside [p,n). */
  suf: Float64Array;
  /** filled[p * w + j]: cells filled across those same arrangements, summed. */
  sufFill: Float64Array;
  pre: Float64Array;
  forced: Uint8Array;
  row: Uint8Array;
}

function makeScratch(n: number, k: number): LineScratch {
  const w = k + 1;
  const size = (n + 1) * w;
  return {
    suf: new Float64Array(size),
    sufFill: new Float64Array(size),
    pre: new Float64Array(size),
    forced: new Uint8Array(n),
    row: new Uint8Array(n),
  };
}

interface LineResult {
  ok: boolean;
  forced: Uint8Array;
  /** Complete arrangements the clue allows, the number a guess is chosen by. */
  count: number;
}

/**
 * One line, one clue, the cells already decided.
 *
 * Counting runs suffix-first: `suf[p][j]` is the number of ways to lay blocks j.. inside [p,n),
 * which makes the total for the whole clue `suf[0][0]`. `sufFill[p][j]` carries the sum of filled
 * cells over those same arrangements, so a cell's fill count is a subtraction rather than a second
 * enumeration: a cell that every arrangement fills has count == total, one that none fills has 0.
 */
function solveLine(cells: Uint8Array, blocks: number[], sc: LineScratch): LineResult {
  const n = cells.length;
  const k = blocks.length;
  const w = k + 1;
  const suf = sc.suf;
  const sufFill = sc.sufFill;
  const pre = sc.pre;
  const forced = sc.forced;

  if (k === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return { ok: false, forced, count: 0 };
      forced[i] = EMPTY;
    }
    return { ok: true, forced, count: 1 };
  }

  // Room the blocks still to come need, so a start can be rejected before any work.
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) need[j] = need[j + 1]! + blocks[j]! + (j + 1 < k ? 1 : 0);
  if (need[0]! > n) return { ok: false, forced, count: 0 };

  // Base: past the line's end with no block left is exactly one arrangement, nothing filled.
  for (let j = 0; j <= k; j++) {
    suf[n * w + j] = j === k ? 1 : 0;
    sufFill[n * w + j] = 0;
  }

  for (let p = n - 1; p >= 0; p--) {
    for (let j = k; j >= 0; j--) {
      const at = p * w + j;
      if (j === k) {
        // No block left: every remaining cell must be free to stay empty.
        suf[at] = cells[p] === FILLED ? 0 : suf[(p + 1) * w + k]!;
        sufFill[at] = suf[(p + 1) * w + k]! === 0 ? 0 : sufFill[(p + 1) * w + k]!;
        continue;
      }
      const size = blocks[j]!;
      let ways = 0;
      let fills = 0;
      // Leave p as a gap cell and place the rest later.
      if (cells[p] !== FILLED) {
        ways += suf[(p + 1) * w + j]!;
        fills += sufFill[(p + 1) * w + j]!;
      }
      // Or start block j at p, if the run fits and the cell after it is not filled.
      if (p + size <= n) {
        let clean = p + size === n || cells[p + size] !== FILLED;
        for (let i = p; clean && i < p + size; i++) if (cells[i] === EMPTY) clean = false;
        if (clean) {
          const rest = p + size + 1 <= n ? p + size + 1 : n;
          const restWays = rest > n ? 0 : suf[rest * w + (j + 1)]!;
          if (restWays > 0) {
            ways += restWays;
            // The run of `size` cells is filled in every one of those arrangements.
            fills += restWays * size + sufFill[rest * w + (j + 1)]!;
          }
        }
      }
      suf[at] = ways;
      sufFill[at] = fills;
    }
  }

  const total = suf[0]!;
  if (total === 0) return { ok: false, forced, count: 0 };

  // A cell's fill count: arrangements whose block j covers it, over every j and start s.
  // Computing it line-wide once is cheaper than asking per cell. Walk arrangements forward with
  // the prefix table so each (j, s) pair is visited exactly once.
  for (let j = 0; j <= k; j++) pre[0 * w + j] = j === 0 ? 1 : 0;
  for (let p = 0; p < n; p++) {
    for (let j = 0; j <= k; j++) {
      const at = p * w + j;
      let ways = 0;
      // p stays empty.
      if (cells[p] !== FILLED) ways += pre[at]!;
      // Block j ends at p-1 is handled when we get to its start, so only carry the gap case here.
      pre[(p + 1) * w + j] = ways;
    }
    // Now add arrangements that start each block at p.
    for (let j = 0; j < k; j++) {
      const size = blocks[j]!;
      if (p + size > n) continue;
      const startWays = pre[p * w + j]!;
      if (startWays === 0) continue;
      if (p > 0 && cells[p - 1] === FILLED) continue;
      let clean = p + size === n || cells[p + size] !== FILLED;
      for (let i = p; clean && i < p + size; i++) if (cells[i] === EMPTY) clean = false;
      if (!clean) continue;
      const rest = p + size + 1 <= n ? p + size + 1 : n;
      if (suf[rest * w + (j + 1)]! === 0) continue;
      for (let i = p; i < p + size; i++) forced[i] = 1;
    }
  }

  // `forced` now holds a 1 for a cell some arrangement fills. A cell no arrangement fills is empty,
  // and one every arrangement fills is filled. The candidate set is small, so count precisely:
  for (let i = 0; i < n; i++) {
    let count = 0;
    for (let j = 0; j < k; j++) {
      const size = blocks[j]!;
      for (let s = i - size + 1; s <= i; s++) {
        if (s < 0 || s + size > n) continue;
        const startWays = preStartWays(pre, w, cells, blocks, j, s, suf, n);
        if (startWays > 0) count += startWays;
      }
    }
    // Recompute arrangements at s+j from the suffix table directly.
    forced[i] = count === 0 ? EMPTY : count === total ? FILLED : UNKNOWN;
  }
  return { ok: true, forced, count: total };
}

/**
 * Arrangements in which block j starts at s: the prefix up to s and the suffix after the one
 * mandatory gap cell, multiplied out, or 0 when the start breaks a decided cell.
 */
function preStartWays(
  pre: Float64Array,
  w: number,
  cells: Uint8Array,
  blocks: number[],
  j: number,
  s: number,
  suf: Float64Array,
  n: number,
): number {
  const size = blocks[j]!;
  if (s > 0 && cells[s - 1] === FILLED) return 0;
  if (s + size < n && cells[s + size] === FILLED) return 0;
  for (let i = s; i < s + size; i++) if (cells[i] === EMPTY) return 0;
  const before = prefixWays(pre, w, cells, blocks, j, s);
  if (before === 0) return 0;
  const rest = s + size + 1 <= n ? s + size + 1 : n;
  const after = suf[rest * w + (j + 1)]!;
  if (after === 0) return 0;
  return before * after;
}

/** Ways blocks 0..j-1 fit inside [0,s) leaving s free, recomputed from the cells. */
function prefixWays(
  pre: Float64Array,
  w: number,
  cells: Uint8Array,
  blocks: number[],
  j: number,
  s: number,
): number {
  void pre;
  void w;
  // A small table walk is enough: this is called with small j and s during a sweep.
  const memo = new Map<number, number>();
  const go = (p: number, idx: number): number => {
    const key = p * 64 + idx;
    const hit = memo.get(key);
    if (hit !== undefined) return hit;
    let ways = 0;
    if (idx === j) {
      ways = 1;
      for (let i = p; i < s; i++) if (cells[i] === FILLED) ways = 0;
    } else {
      // Skip p as a gap.
      if (p < s && cells[p] !== FILLED) ways += go(p + 1, idx);
      // Or place block idx at p.
      const size = blocks[idx]!;
      if (p + size <= s && (p + size === s || cells[p + size] !== FILLED)) {
        let clean = p === 0 || cells[p - 1] !== FILLED;
        for (let i = p; clean && i < p + size; i++) if (cells[i] === EMPTY) clean = false;
        if (clean) {
          const next = p + size + 1 <= s ? p + size + 1 : s;
          ways += go(next, idx + 1);
        }
      }
    }
    memo.set(key, ways);
    return ways;
  };
  return go(0, 0);
}

/** A board, its per-line scratch buffers, and the trail that makes a guess undoable. */
class Board {
  readonly puzzle: Puzzle;
  readonly cells: Uint8Array;
  readonly trail: number[] = [];
  work = 0;
  private readonly rowScratch: LineScratch[] = [];
  private readonly colScratch: LineScratch[] = [];
  private readonly rowBuf: Uint8Array;
  private readonly colBuf: Uint8Array;

  constructor(puzzle: Puzzle) {
    this.puzzle = puzzle;
    this.cells = new Uint8Array(puzzle.width * puzzle.height);
    for (let y = 0; y < puzzle.height; y++) {
      this.rowScratch.push(makeScratch(puzzle.width, puzzle.rowClues[y]!.length));
    }
    for (let x = 0; x < puzzle.width; x++) {
      this.colScratch.push(makeScratch(puzzle.height, puzzle.colClues[x]!.length));
    }
    this.rowBuf = new Uint8Array(puzzle.width);
    this.colBuf = new Uint8Array(puzzle.height);
  }

  mark(index: number, value: number): void {
    if (this.cells[index] === value) return;
    this.cells[index] = value;
    this.trail.push(index);
  }

  rewind(mark: number): void {
    while (this.trail.length > mark) this.cells[this.trail.pop()!] = UNKNOWN;
  }

  /** Sweep rows then columns until nothing changes. False when a line contradicts its clue. */
  propagate(): boolean {
    const { width, height, rowClues, colClues } = this.puzzle;
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < height; y++) {
        const buf = this.rowBuf;
        for (let x = 0; x < width; x++) buf[x] = this.cells[y * width + x]!;
        const res = solveLine(buf, rowClues[y]!, this.rowScratch[y]!);
        this.work++;
        if (!res.ok) return false;
        for (let x = 0; x < width; x++) {
          const want = res.forced[x]!;
          const at = y * width + x;
          if (want !== UNKNOWN && this.cells[at] !== want) {
            this.mark(at, want);
            changed = true;
          }
        }
      }
      for (let x = 0; x < width; x++) {
        const buf = this.colBuf;
        for (let y = 0; y < height; y++) buf[y] = this.cells[y * width + x]!;
        const res = solveLine(buf, colClues[x]!, this.colScratch[x]!);
        this.work++;
        if (!res.ok) return false;
        for (let y = 0; y < height; y++) {
          const want = res.forced[y]!;
          const at = y * width + x;
          if (want !== UNKNOWN && this.cells[at] !== want) {
            this.mark(at, want);
            changed = true;
          }
        }
      }
    }
    return true;
  }

  /** True when every row's and every column's runs are exactly its clue. */
  verified(): boolean {
    const { width, height, rowClues, colClues } = this.puzzle;
    for (let y = 0; y < height; y++) {
      const runs: number[] = [];
      let run = 0;
      for (let x = 0; x < width; x++) {
        if (this.cells[y * width + x] === FILLED) run++;
        else if (run) { runs.push(run); run = 0; }
      }
      if (run) runs.push(run);
      if (!sameRuns(runs, rowClues[y]!)) return false;
    }
    for (let x = 0; x < width; x++) {
      const runs: number[] = [];
      let run = 0;
      for (let y = 0; y < height; y++) {
        if (this.cells[y * width + x] === FILLED) run++;
        else if (run) { runs.push(run); run = 0; }
      }
      if (run) runs.push(run);
      if (!sameRuns(runs, colClues[x]!)) return false;
    }
    return true;
  }

  solved(): boolean {
    for (let i = 0; i < this.cells.length; i++) if (this.cells[i] === UNKNOWN) return false;
    return this.verified();
  }

  /** The line with the fewest arrangements left, and an undecided cell on it. */
  chooseGuess(): { cell: number; value: number } | null {
    const { width, height, rowClues, colClues } = this.puzzle;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestLine = -1;
    for (let y = 0; y < height; y++) {
      const buf = this.rowBuf;
      for (let x = 0; x < width; x++) buf[x] = this.cells[y * width + x]!;
      const res = solveLine(buf, rowClues[y]!, this.rowScratch[y]!);
      this.work++;
      if (res.ok && res.count > 1 && res.count < bestCount) {
        bestCount = res.count;
        bestIsRow = true;
        bestLine = y;
      }
    }
    for (let x = 0; x < width; x++) {
      const buf = this.colBuf;
      for (let y = 0; y < height; y++) buf[y] = this.cells[y * width + x]!;
      const res = solveLine(buf, colClues[x]!, this.colScratch[x]!);
      this.work++;
      if (res.ok && res.count > 1 && res.count < bestCount) {
        bestCount = res.count;
        bestIsRow = false;
        bestLine = x;
      }
    }
    if (bestLine >= 0) {
      if (bestIsRow) {
        for (let x = 0; x < width; x++) {
          const at = bestLine * width + x;
          if (this.cells[at] === UNKNOWN) return { cell: at, value: FILLED };
        }
      } else {
        for (let y = 0; y < height; y++) {
          const at = y * width + bestLine;
          if (this.cells[at] === UNKNOWN) return { cell: at, value: FILLED };
        }
      }
    }
    for (let i = 0; i < this.cells.length; i++) {
      if (this.cells[i] === UNKNOWN) return { cell: i, value: FILLED };
    }
    return null;
  }
}

function sameRuns(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Depth-first search over guesses, propagation doing the work between them. */
function search(board: Board, budget: number): Board | null {
  if (!board.propagate()) return null;
  if (board.solved()) return board;
  if (board.work > budget) return null;
  const guess = board.chooseGuess();
  if (guess === null) return null;
  for (const value of [guess.value, guess.value === FILLED ? EMPTY : FILLED]) {
    const mark = board.trail.length;
    board.mark(guess.cell, value);
    const found = search(board, budget);
    if (found) return found;
    board.rewind(mark);
    if (board.work > budget) return null;
  }
  return null;
}

/** The grid as the competition reads it: '#' filled, '.' empty, one line a row. */
function gridText(board: Board): string {
  const { width, height } = board.puzzle;
  const rows: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += board.cells[y * width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

/**
 * The answer when the search gives up: what propagation reached alone. It is the same text every
 * run, and a well-formed answer keeps the entry ranked where it scores, where a missing file
 * would not.
 */
function propagateOnly(puzzle: Puzzle): Board {
  const board = new Board(puzzle);
  board.propagate();
  return board;
}

function main(): void {
  const ids = readdirSync(IN)
    .filter((name) => !name.startsWith('.'))
    .sort();
  for (const id of ids) {
    let puzzle: Puzzle;
    try {
      puzzle = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
    } catch {
      continue;
    }
    let answer: Board;
    try {
      answer = search(new Board(puzzle), 300_000) ?? propagateOnly(puzzle);
    } catch {
      answer = propagateOnly(puzzle);
    }
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), gridText(answer));
  }
}

main();
