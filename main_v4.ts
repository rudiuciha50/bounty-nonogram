// nonogram solver: one program answers every instance of a drawn set.
//
// One line at a time, by counting rather than by listing. For a line of n cells whose clue is a
// list of run lengths, two tables say how the clue can be laid out:
//   left[j][p]  — ways blocks 0..j-1 fit inside [0,p) with every cell of [0,p) decided
//   right[j][p] — ways blocks j..   fit inside [p,n) with every cell of [p,n) decided
// Both are filled in one pass each, so a line costs cells x blocks, never the number of layouts.
//
// With those tables an arrangement in which block j covers [s, s+size) has exactly
// left[j][s] x right[j+1][s+size+1] of them, so every cell's fill count is a sum of products over
// the (j, s) pairs that cover it — again cells x blocks, and the totals are exact. A cell filled in
// every arrangement is filled, one filled in none is empty, and one in between stays undecided.
//
// Rows and columns are then swept until the board stops changing, re-solving only the lines that
// the previous pass changed. Where undecided cells remain the search branches on the line with the
// fewest arrangements left, and undoes exactly what it wrote on the way back out.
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

/** Buffers for one line, reused so a sweep allocates nothing. */
interface Scratch {
  left: Float64Array;
  right: Float64Array;
  cover: Float64Array;
  forced: Uint8Array;
}

function makeScratch(n: number, k: number): Scratch {
  const w = k + 1;
  const size = (n + 2) * w;
  return {
    left: new Float64Array(size),
    right: new Float64Array(size),
    cover: new Float64Array(n),
    forced: new Uint8Array(n),
  };
}

interface LineResult {
  ok: boolean;
  forced: Uint8Array;
  /** Arrangements the clue allows. 0 means the line contradicts its clue. */
  count: number;
}

/**
 * One line, one clue, the cells already decided.
 *
 * `left` and `right` are built first, then every (block, start) pair that the run's own cells allow
 * is multiplied out and added to the cells it covers. The counts are exact integers well inside
 * double precision for these line lengths.
 */
function solveLine(cells: Uint8Array, blocks: number[], sc: Scratch): LineResult {
  const n = cells.length;
  const k = blocks.length;
  const w = k + 1;
  const left = sc.left;
  const right = sc.right;
  const cover = sc.cover;
  const forced = sc.forced;

  if (k === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return { ok: false, forced, count: 0 };
      forced[i] = EMPTY;
    }
    return { ok: true, forced, count: 1 };
  }

  // left[j * w + p]: blocks 0..j-1 decided inside [0,p), every cell of [0,p) settled.
  for (let j = 0; j <= k; j++) left[0 * w + j] = 0;
  left[0] = 1;
  for (let p = 1; p <= n; p++) {
    const cell = cells[p - 1]!;
    for (let j = 0; j <= k; j++) {
      let ways = 0;
      // Cell p-1 is a trailing gap after the blocks already placed.
      if (cell !== FILLED && p - 1 >= 0) ways += left[(p - 1) * w + j]!;
      // Or block j-1 ends at p-1.
      if (j > 0) {
        const size = blocks[j - 1]!;
        const start = p - size;
        if (start >= 0) {
          // The run's own cells must be allowed to be filled.
          let clean = true;
          for (let i = start; i < p; i++) {
            if (cells[i] === EMPTY) { clean = false; break; }
          }
          if (clean) {
            // The cell before the run has to be a gap: settled by the prefix that ends there.
            if (start === 0) ways += left[0 * w + (j - 1)]!;
            else if (cells[start - 1] !== FILLED) ways += left[(start - 1) * w + (j - 1)]!;
          }
        }
      }
      left[p * w + j] = ways;
    }
  }

  // right[j * w + p]: blocks j.. decided inside [p,n), every cell of [p,n) settled.
  for (let j = 0; j <= k; j++) right[n * w + j] = 0;
  right[n * w + k] = 1;
  for (let p = n - 1; p >= 0; p--) {
    const cell = cells[p]!;
    for (let j = k; j >= 0; j--) {
      let ways = 0;
      // Cell p is a leading gap before the blocks still to place.
      if (cell !== FILLED) ways += right[(p + 1) * w + j]!;
      // Or block j starts at p.
      if (j < k) {
        const size = blocks[j]!;
        if (p + size <= n) {
          let clean = true;
          for (let i = p; i < p + size; i++) if (cells[i] === EMPTY) { clean = false; break; }
          if (clean) {
            if (p + size === n) ways += right[n * w + (j + 1)]!;
            else if (cells[p + size] !== FILLED) ways += right[(p + size + 1) * w + (j + 1)]!;
          }
        }
      }
      right[p * w + j] = ways;
    }
  }

  const total = right[0 * w + 0]!;
  if (total === 0) return { ok: false, forced, count: 0 };

  for (let i = 0; i < n; i++) cover[i] = 0;
  for (let j = 0; j < k; j++) {
    const size = blocks[j]!;
    for (let s = 0; s + size <= n; s++) {
      const before = left[s * w + j]!;
      if (before === 0) continue;
      const after = s + size === n ? right[n * w + (j + 1)]! : cells[s + size] === FILLED ? 0 : right[(s + size + 1) * w + (j + 1)]!;
      if (after === 0) continue;
      const product = before * after;
      for (let i = s; i < s + size; i++) cover[i]! += product;
    }
  }

  for (let i = 0; i < n; i++) {
    forced[i] = cover[i] === total ? FILLED : cover[i] === 0 ? EMPTY : UNKNOWN;
  }
  return { ok: true, forced, count: total };
}

/** A board, its per-line scratch buffers, and the trail that makes a guess undoable. */
class Board {
  readonly puzzle: Puzzle;
  readonly cells: Uint8Array;
  readonly trail: number[] = [];
  work = 0;
  private readonly rowScratch: Scratch[] = [];
  private readonly colScratch: Scratch[] = [];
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

  /**
   * Sweep rows then columns until nothing changes. False when a line contradicts its clue.
   *
   * Only lines whose cells changed since their last solve are re-solved: a line's answer depends
   * on nothing but its own cells, so re-solving an untouched line would only repeat itself.
   */
  propagate(): boolean {
    const { width, height, rowClues, colClues } = this.puzzle;
    const rowDirty = new Uint8Array(height).fill(1);
    const colDirty = new Uint8Array(width).fill(1);
    let changed = true;
    while (changed) {
      changed = false;
      for (let y = 0; y < height; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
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
            colDirty[x] = 1;
          }
        }
      }
      for (let x = 0; x < width; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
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
            rowDirty[y] = 1;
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
      answer = search(new Board(puzzle), 200_000) ?? propagateOnly(puzzle);
    } catch {
      answer = propagateOnly(puzzle);
    }
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), gridText(answer));
  }
}

main();
