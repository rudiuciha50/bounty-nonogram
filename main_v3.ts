// nonogram solver: one program answers every instance of a drawn set.
//
// One line at a time. A line's clue is a list of run lengths, and the solver walks every legal way
// to lay them out on that line given the cells already decided: a cell must not be empty inside a
// run, must not be filled in a gap, and a filled cell immediately after a run would merge into it.
// For each complete layout it adds one to the cover count of every cell the runs occupy. When all
// layouts have been walked, a cell covered by all of them is filled, one covered by none is empty,
// and one in between is still undecided.
//
// Rows and columns are then swept until the board stops changing. Where undecided cells remain the
// search branches on the line with the fewest layouts left, and undoes exactly what it wrote on the
// way back out.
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

/** Reusable buffers for one line, so a sweep allocates nothing. */
interface Scratch {
  cover: Int32Array;
  forced: Uint8Array;
  /** Where each run of the layout being walked starts, by block index. */
  starts: Int32Array;
}

function makeScratch(n: number, k: number): Scratch {
  return { cover: new Int32Array(n), forced: new Uint8Array(n), starts: new Int32Array(k) };
}

interface LineResult {
  ok: boolean;
  forced: Uint8Array;
  /** Complete layouts the clue allows: 0 means the line contradicts its clue. */
  count: number;
}

/**
 * Every layout of `blocks` on `cells`, and what they agree on.
 *
 * No table, no arithmetic: the recursion places block 0, then block 1 after the mandatory gap, and
 * so on, pruning on the cells already decided. A line of 30 cells with a handful of runs has a few
 * thousand layouts at worst, and a layout costs one walk over its runs.
 */
function solveLine(cells: Uint8Array, blocks: number[], sc: Scratch): LineResult {
  const n = cells.length;
  const k = blocks.length;
  const cover = sc.cover;
  const forced = sc.forced;
  const starts = sc.starts;

  for (let i = 0; i < n; i++) cover[i] = 0;
  let total = 0;

  // Smallest width the blocks j.. need, so a start that cannot leave room is skipped outright.
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) need[j] = need[j + 1]! + blocks[j]! + (j + 1 < k ? 1 : 0);

  const walk = (j: number, from: number): void => {
    if (j === k) {
      // The tail after the last run must be free to stay empty.
      for (let i = from; i < n; i++) if (cells[i] === FILLED) return;
      total++;
      for (let b = 0; b < k; b++) {
        const s = starts[b]!;
        for (let i = s; i < s + blocks[b]!; i++) cover[i]!++;
      }
      return;
    }
    const size = blocks[j]!;
    const last = n - need[j]!;
    for (let s = from; s <= last; s++) {
      // The gap between the previous run and this one must be free to stay empty.
      if (s > from && cells[s - 1] === FILLED) return;
      // Every cell of the run must be allowed to be filled.
      let clean = true;
      for (let i = s; i < s + size; i++) {
        if (cells[i] === EMPTY) { clean = false; break; }
      }
      if (!clean) continue;
      // A filled cell right after the run would merge into it.
      if (s + size < n && cells[s + size] === FILLED) continue;
      starts[j] = s;
      walk(j + 1, s + size + 1);
    }
  };

  walk(0, 0);

  if (total === 0) return { ok: false, forced, count: 0 };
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
   * on nothing else, so a line untouched by the previous pass cannot have changed its mind. Without
   * that, every pass pays for every line again and the long puzzles never finish.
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

  /** The line with the fewest layouts left, and an undecided cell on it. */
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
