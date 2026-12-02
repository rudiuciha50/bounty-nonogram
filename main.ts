// nonogram solver: one program answers every instance of a drawn set.
//
// Stage 1 (this commit): the puzzle reader and the line engine. A line's clue is a list of block
// lengths; the engine answers, for one line and its current cells, which cells are filled in every
// consistent placement and which are empty in every one. It walks a state graph with two passes
// (forward reachable, backward completable) instead of listing placements, so a 70-cell line with
// twenty blocks costs a few thousand steps and never explodes.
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
 * One line's deduction. `cells` holds the line's marks in reading order, `blocks` its clue; the answer
 * is written into `outFill`/`outEmpty` (one flag per cell). Returns false when no placement agrees
 * with the marks, which means the caller's grid is already contradictory.
 */
function lineDeduce(blocks: number[], cells: Uint8Array, outFill: Uint8Array, outEmpty: Uint8Array): boolean {
  const n = cells.length;
  const m = blocks.length;
  outFill.fill(0, 0, n);
  outEmpty.fill(0, 0, n);
  // A block that cannot fit at all, or blocks whose lengths plus their gaps overrun the line.
  let need = m - 1;
  for (let j = 0; j < m; j++) need += blocks[j]!;
  if (need > n) return false;
  for (let j = 0; j < m; j++) if (blocks[j]! > n) return false;

  // empties[i] counts cells marked EMPTY in cells[0..i), so a block's span is checked in one step.
  const empties = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) empties[i + 1] = empties[i]! + (cells[i] === EMPTY ? 1 : 0);
  const spanClear = (s: number, len: number): boolean => empties[s + len] === empties[s];

  // A state is (cell, blocks placed, justAfterBlock): after a block the next cell must be a gap, so
  // two blocks never touch. That flag is what keeps blocks apart without inventing a phantom cell.
  const stride = (m + 1) * 2;
  const idx = (i: number, j: number, after: number): number => i * stride + j * 2 + after;
  const fwd = new Uint8Array((n + 1) * stride);
  fwd[idx(0, 0, 0)] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= m; j++) {
      for (let after = 0; after < 2; after++) {
        if (!fwd[idx(i, j, after)]) continue;
        // Leave this cell empty (the only move right after a block).
        if (cells[i] !== FILLED) fwd[idx(i + 1, j, 0)] = 1;
        // Or start the next block here.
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

function main(): void {
  const ids = readdirSync(IN_DIR).filter((d) => !d.startsWith('.')).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
    const { width, height } = puzzle;
    const grid = new Uint8Array(width * height);
    // One pass of line solving on its own; propagation and search come in later stages.
    for (let y = 0; y < height; y++) {
      const cells = new Uint8Array(width);
      for (let x = 0; x < width; x++) cells[x] = grid[y * width + x]!;
      const fill = new Uint8Array(width);
      const empty = new Uint8Array(width);
      if (!lineDeduce(puzzle.rowClues[y]!, cells, fill, empty)) continue;
      for (let x = 0; x < width; x++) {
        if (fill[x]) grid[y * width + x] = FILLED;
        else if (empty[x]) grid[y * width + x] = EMPTY;
      }
    }
    const out: string[] = [];
    for (let y = 0; y < height; y++) {
      let row = '';
      for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
      out.push(row);
    }
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
