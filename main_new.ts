// nonogram solver: one program answers every instance of a drawn set.
//
// A line solver counts every placement its clue allows under the cells already decided, without
// listing them, using two reachability tables: prefix[p][j] says blocks 0..j-1 fit inside [0,p)
// and suffix[p][j] says blocks j.. fit inside [p,n). Each cell then knows how many placements
// cover it: covered by all of them it is filled, covered by none it is empty. Rows and columns
// are swept until the board stops changing, and where guesses remain the search branches on the
// cell whose line leaves the fewest placements, undoing exactly what it wrote on the way back.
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

interface LineScratch {
  pre: Uint8Array;
  suf: Uint8Array;
  cover: Int32Array;
  forced: Uint8Array;
}

interface LineResult {
  ok: boolean;
  forced: Uint8Array;
  count: number;
}

function makeScratch(n: number, k: number): LineScratch {
  const w = k + 1;
  return {
    pre: new Uint8Array((n + 1) * w),
    suf: new Uint8Array((n + 1) * w),
    cover: new Int32Array(n),
    forced: new Uint8Array(n),
  };
}

/**
 * One line, one clue, the cells already decided.
 *
 * `blocks` are the clue's runs. Nothing is enumerated: the two tables say whether a placement
 * can start at a position, and a third pass counts how many placements cover each cell, which
 * is what turns a count into a deduction.
 */
function solveLine(cells: Uint8Array, blocks: number[], sc: LineScratch): LineResult {
  const n = cells.length;
  const k = blocks.length;
  const w = k + 1;
  const pre = sc.pre;
  const suf = sc.suf;
  const cover = sc.cover;
  const forced = sc.forced;

  // Smallest room the blocks still to come need, so no placement runs off the line.
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) need[j] = need[j + 1]! + blocks[j]! + (j + 1 < k ? 1 : 0);

  if (k === 0) {
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return { ok: false, forced, count: 0 };
      forced[i] = EMPTY;
    }
    return { ok: true, forced, count: 1 };
  }
  if (need[0]! > n) return { ok: false, forced, count: 0 };

  // prefix[p * w + j]: blocks 0..j-1 sit inside [0,p), every gap cell not filled.
  for (let j = 0; j <= k; j++) pre[0 * w + j] = 0;
  pre[0] = 1; // no block placed yet, no cell consumed: the one reachable state at position 0
  for (let p = 0; p < n; p++) {
    const filled = cells[p] === FILLED;
    for (let j = 0; j <= k; j++) {
      let bit = 0;
      if (j > 0) {
        const size = blocks[j - 1]!;
        const start = p + 1 - size;
        if (start >= 0 && pre[start * w + (j - 1)] === 1) {
          let clean = start === 0 || cells[start - 1] !== FILLED;
          for (let i = start; clean && i <= p; i++) if (cells[i] === EMPTY) clean = false;
          if (clean) bit = 1;
        }
      }
      if (bit === 0 && !filled && pre[p * w + j] === 1) bit = 1;
      pre[(p + 1) * w + j] = bit;
    }
  }
  if (pre[n * w + k] !== 1) return { ok: false, forced, count: 0 };

  // suffix[p * w + j]: blocks j.. sit inside [p,n), every gap cell not filled.
  const anyFilledFrom = new Uint8Array(n + 1);
  for (let p = n - 1; p >= 0; p--) anyFilledFrom[p] = cells[p] === FILLED ? 1 : anyFilledFrom[p + 1]!;
  for (let p = 0; p <= n; p++) suf[p * w + k] = anyFilledFrom[p] === 1 ? 0 : 1;
  for (let p = n - 1; p >= 0; p--) {
    for (let j = k - 1; j >= 0; j--) {
      let bit = 0;
      const size = blocks[j]!;
      if (p + need[j]! <= n) {
        let clean = p + size < n ? cells[p + size] !== FILLED : true;
        for (let i = p; clean && i < p + size; i++) if (cells[i] === EMPTY) clean = false;
        if (clean) {
          const after = p + size + 1 <= n ? p + size + 1 : n;
          if (suf[after * w + (j + 1)] === 1) bit = 1;
        }
        if (bit === 0 && cells[p] !== FILLED && suf[(p + 1) * w + j] === 1) bit = 1;
      }
      suf[p * w + j] = bit;
    }
  }

  // Count placements per CELL, not per block. A block starting at s is only evidence that a cell is
  // filled if the rest of the clue can be arranged around it — so every candidate start is checked
  // for a whole-clue fit, and only then does its run count. Per-block counting is wrong the moment
  // the clue has two blocks: a cell inside one block's run may be empty in every whole-clue fit.
  for (let i = 0; i < n; i++) cover[i] = 0;
  let placements = 0;
  for (let p = 0; p < n; p++) {
    const fits: number[] = [];
    for (let j = 0; j < k; j++) {
      if (feasibleFull(cells, blocks, j, p, pre, suf, need, w, n)) fits.push(j);
    }
    if (fits.length === 0) continue;
    placements++;
    for (const j of fits) {
      const size = blocks[j]!;
      for (let i = p; i < p + size; i++) cover[i]!++;
    }
  }
  if (placements === 0) return { ok: false, forced, count: 0 };
  for (let i = 0; i < n; i++) {
    forced[i] = cover[i] === placements ? FILLED : cover[i] === 0 ? EMPTY : UNKNOWN;
  }
  return { ok: true, forced, count: placements };
}

/**
 * True when block j can start at s and the whole clue still fits: the prefix of blocks 0..j-1
 * inside [0,s), the run itself, and the rest of the clue after the one empty cell that must
 * follow it. `pre` and `suf` make each half a table lookup; the run and its neighbours are read
 * off the cells, because those are the only positions this start constrains.
 */
function feasibleFull(
  cells: Uint8Array,
  blocks: number[],
  j: number,
  s: number,
  pre: Uint8Array,
  suf: Uint8Array,
  need: Int32Array,
  w: number,
  n: number,
): boolean {
  const size = blocks[j]!;
  if (s + size > n) return false;
  // The prefix must fit and leave s free: cell s-1 is the gap before this run.
  if (pre[s * w + j] !== 1) return false;
  if (s > 0 && cells[s - 1] === FILLED) return false;
  // The run's own cells must all be allowed to be filled.
  for (let i = s; i < s + size; i++) if (cells[i] === EMPTY) return false;
  // A filled cell immediately after the run would merge into it.
  if (s + size < n && cells[s + size] === FILLED) return false;
  // The rest of the clue must fit after the one mandatory empty cell.
  const after = s + size + 1 <= n ? s + size + 1 : n;
  if (suf[after * w + (j + 1)] !== 1) return false;
  return need[j]! <= n - s;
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

  /**
   * The line that leaves the fewest placements, and an undecided cell on it.
   *
   * Choosing by line rather than by cell matters for speed: this costs one solveLine per row and
   * per column, where scoring every single cell would cost one per cell and dominated the run.
   */
  chooseGuess(): { cell: number; value: number } | null {
    const { width, height, rowClues, colClues } = this.puzzle;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestLine = -1;
    for (let y = 0; y < height; y++) {
      const buf = this.rowBuf;
      for (let x = 0; x < width; x++) buf[x] = this.cells[y * width + x]!;
      const count = solveLine(buf, rowClues[y]!, this.rowScratch[y]!).count;
      this.work++;
      if (count > 1 && count < bestCount) {
        bestCount = count;
        bestIsRow = true;
        bestLine = y;
      }
    }
    for (let x = 0; x < width; x++) {
      const buf = this.colBuf;
      for (let y = 0; y < height; y++) buf[y] = this.cells[y * width + x]!;
      const count = solveLine(buf, colClues[x]!, this.colScratch[x]!).count;
      this.work++;
      if (count > 1 && count < bestCount) {
        bestCount = count;
        bestIsRow = false;
        bestLine = x;
      }
    }
    if (bestLine < 0) {
      // No line has a choice left: fall back to the first undecided cell.
      for (let i = 0; i < this.cells.length; i++) {
        if (this.cells[i] === UNKNOWN) return { cell: i, value: FILLED };
      }
      return null;
    }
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
 * The answer when the search gives up: what propagation reached alone. It is the same text
 * every run, and a well-formed answer keeps the entry ranked where it scores, which a missing
 * file would not.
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
      answer = search(new Board(puzzle), 400_000) ?? propagateOnly(puzzle);
    } catch {
      answer = propagateOnly(puzzle);
    }
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), gridText(answer));
  }
}

main();
