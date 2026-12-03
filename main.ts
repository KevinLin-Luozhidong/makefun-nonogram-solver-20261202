// Nonogram solver: exact line propagation by forward/backward placement DP,
// full probing, and depth-first search under a deterministic work budget.
//
// One run answers a whole set (10 instances) inside 60 s: every cutoff is a
// count of line solves, never the wall clock, so two executions write the
// same bytes. A puzzle is all or nothing (1,000 points when every clue is
// satisfied, else 0), so the search spends its budget on finishing puzzles
// rather than on polishing partial grids.
//
// Usage (local): MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out
//   node main.ts        (in the container: node /bot/main.ts, /input, /output)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * One line solved exactly. `cells` holds the line's current states (0 unknown,
 * 1 filled, 2 empty); `blocks` its clue. Writes into `out` the state every
 * placement consistent with the clue agrees on (UNKNOWN where placements
 * disagree) and returns true, or returns false when no placement fits.
 *
 * Method: forward table fwd[j][i] = the first j blocks fit inside cells
 * [0, i); backward table bwd[j][i] = blocks j..k-1 fit inside cells [i, L).
 * A cell may be empty when some split (j blocks before it, the rest after
 * it) is feasible; it may be filled when some block covers it with feasible
 * placements on both sides. Scratch arrays are owned by the caller and
 * reused across calls, so a line solve allocates nothing.
 */
function solveLine(
  cells: Int8Array,
  blocks: number[],
  out: Int8Array,
  fwd: Uint8Array,
  bwd: Uint8Array,
): boolean {
  const L = cells.length;
  const k = blocks.length;
  const W1 = L + 1;
  const W2 = L + 2;
  // Prefix counts of filled / empty cells, for O(1) "no filled/empty in [a,b)".
  // Stored in the head of fwd/bwd scratch is not possible (they are Uint8);
  // use two small Int32 scratch rows passed via closure-free module arrays.
  const filledBefore = lineScratchFilled;
  const emptyBefore = lineScratchEmpty;
  filledBefore[0] = 0;
  emptyBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;

  // Edge entries the recurrences below never write: no block fits in an
  // empty prefix/suffix. The scratch arrays are reused across calls, so
  // these must be zeroed explicitly (a stale 1 here invents placements).
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;

  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = blocks[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = blocks[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when a split around it is feasible; it can be filled
  // when some block covers it with feasible placements on both sides.
  const fillCover = lineScratchCover;
  fillCover.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = blocks[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillCover[s]++;
      fillCover[e]--;
    }
  }
  let covering = 0;
  for (let c = 0; c < L; c++) {
    covering += fillCover[c]!;
    const canFill = covering > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty = true;
        break;
      }
    }
    if (cells[c] === FILLED) {
      if (!canFill) return false;
      out[c] = FILLED;
    } else if (cells[c] === EMPTY) {
      if (!canEmpty) return false;
      out[c] = EMPTY;
    } else {
      if (!canFill && !canEmpty) return false;
      out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
  }
  return true;
}

// Module-level reusable scratch (single-threaded; sizes cover the largest line).
const lineScratchFilled = new Int32Array(128);
const lineScratchEmpty = new Int32Array(128);
const lineScratchCover = new Int32Array(128);

type Settle = 'solved' | 'stuck' | 'contradiction';

class Solver {
  readonly W: number;
  readonly H: number;
  readonly rows: number[][];
  readonly cols: number[][];
  /** Line solves spent so far; the only budget the search reads. */
  work = 0;
  workLimit: number;
  /** Line solves spent on probing at the current node; probing stops past this. */
  probeCap: number;
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private rowBuf = new Int8Array(128);
  private rowOut = new Int8Array(128);
  private colBuf = new Int8Array(128);
  private colOut = new Int8Array(128);

  constructor(puzzle: Puzzle, workLimit: number, probeCap: number) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.workLimit = workLimit;
    this.probeCap = probeCap;
    const maxK = Math.max(1, ...puzzle.rows.map((r) => r.length), ...puzzle.cols.map((c) => c.length));
    const maxL = Math.max(puzzle.width, puzzle.height);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
  }

  /** Propagate to a fixed point; only dirty lines are re-solved. */
  propagate(grid: Int8Array, rowDirty?: Uint8Array, colDirty?: Uint8Array): Settle {
    const { W, H } = this;
    const rd = rowDirty ?? new Uint8Array(H).fill(1);
    const cd = colDirty ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          // A fully assigned line can still break its clue (filled by a
          // crossing line); skipping it would let an impossible branch live
          // until final verification. Reject it here instead.
          if (!sameClue(lineClue(grid, y * W, W, 1), this.rows[y]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.workLimit) return 'stuck';
        if (!solveLine(this.rowBuf.subarray(0, W), this.rows[y]!, this.rowOut.subarray(0, W), this.fwd, this.bwd))
          return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            cd[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!sameClue(lineClue(grid, x, H, W), this.cols[x]!)) return 'contradiction';
          continue;
        }
        if (++this.work > this.workLimit) return 'stuck';
        if (!solveLine(this.colBuf.subarray(0, H), this.cols[x]!, this.colOut.subarray(0, H), this.fwd, this.bwd))
          return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rd[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { W, H } = this;
    const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(lineClue(grid, y * W, W, 1), this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!same(lineClue(grid, x, H, W), this.cols[x]!)) return false;
    }
    return true;
  }

  /** One trial: set a cell, propagate on a copy, report the outcome. */
  private trial(grid: Int8Array, cell: number, value: number): { status: Settle; grid: Int8Array } {
    const g = grid.slice();
    g[cell] = value;
    const { W, H } = this;
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    rd[(cell / W) | 0] = 1;
    cd[cell % W] = 1;
    return { status: this.propagate(g, rd, cd), grid: g };
  }

  /**
   * Full probing: every unknown cell tried both ways. A value that
   * contradicts is ruled out (the other is set); cells both trials agree
   * on are set. Repeats until a full pass moves nothing. Bounded by `cap`
   * line solves at this node so one node never burns the whole budget.
   */
  probe(grid: Int8Array, cap: number): Settle {
    const startWork = this.work;
    const capAt = startWork + cap;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > capAt) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (this.work > this.workLimit || this.work > capAt) return 'stuck';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            const r = this.propagate(grid);
            if (r !== 'stuck') return r;
            moved = true;
          }
        }
        if (this.work > capAt) return 'stuck';
      }
    }
    return 'stuck';
  }

  /** The unknown cell whose row and column together know the least: most constrained first. */
  private branchCell(grid: Int8Array): number {
    const { W, H } = this;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
        rowUnk[y]++;
        colUnk[x]++;
      }
    let best = -1;
    let bestScore = Infinity;
    for (let y = 0; y < H; y++) {
      if (rowUnk[y] === 0) continue;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const s = rowUnk[y]! + colUnk[x]!;
        if (s < bestScore) {
          bestScore = s;
          best = y * W + x;
        }
      }
    }
    return best;
  }

  /**
   * Depth-first search; probing runs at every node, capped per node.
   * `changedCell` (>= 0) marks only that cell's row and column dirty: a
   * child of a fixed-point parent changes exactly one cell, so a full
   * re-propagation would re-solve ~140 lines for nothing.
   */
  search(grid: Int8Array, depth: number, changedCell = -1): Int8Array | null {
    let status: Settle;
    if (changedCell >= 0) {
      const rd = new Uint8Array(this.H);
      const cd = new Uint8Array(this.W);
      rd[(changedCell / this.W) | 0] = 1;
      cd[changedCell % this.W] = 1;
      status = this.propagate(grid, rd, cd);
    } else {
      status = this.propagate(grid);
    }
    if (status === 'solved') return grid;
    if (status === 'contradiction' || this.work > this.workLimit) return null;
    // Probe hard at the root, cheaper deeper: probing prunes the tree far
    // more than the line solves it costs, but a deep node must not eat the
    // budget one probe at a time. (The shift is clamped: JS masks shift
    // distances mod 32, so an unclamped shift at depth 31 would restore
    // the full cap.)
    const cap = depth === 0 ? this.probeCap : Math.max(2000, this.probeCap >> Math.min(depth + 1, 10));
    const p = this.probe(grid, cap);
    if (p === 'solved') return grid;
    if (p === 'contradiction' || this.work > this.workLimit) return null;
    const r = this.propagate(grid);
    if (r === 'solved') return grid;
    if (r === 'contradiction' || this.work > this.workLimit) return null;
    const cell = this.branchCell(grid);
    if (cell < 0) return this.verify(grid) ? grid : null;
    // Dense planted grids (about half the cells filled): filled first.
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.search(g, depth + 1, cell);
      if (r !== null) return r;
      if (this.work > this.workLimit) return null;
    }
    return null;
  }

  /** Solve one puzzle; always returns a format-valid grid (solved or best effort). */
  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const found = this.search(grid, 0);
    if (found !== null) return { grid: found, solved: true };
    return { grid: fallbackGrid(this), solved: false };
  }
}

/** The block lengths of one line of a grid: cells from `start`, `step` apart. */
function lineClue(grid: Int8Array, start: number, len: number, step: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether two clue lists are identical. */
function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** Best effort for an unsolved puzzle: the propagated grid, unknowns as empty. */
function fallbackGrid(solver: Solver): Int8Array {
  const grid = new Int8Array(solver.W * solver.H);
  solver.propagate(grid);
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function gridText(grid: Int8Array, width: number, height: number): string {
  const lines: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  // Work budget by size: small puzzles need little, big ones get a capped
  // share only — exact search cannot crack 60+ grids (the kit's own search
  // fails them at 5M work), so a big budget there only burns wall time.
  // (Work units are line solves; the total stays far inside the 60 s wall.)
  const workLimit = cells <= 800 ? 100_000 : cells <= 2_500 ? 300_000 : 60_000;
  const probeCap = cells <= 800 ? 25_000 : cells <= 2_500 ? 100_000 : 30_000;
  const solver = new Solver(puzzle, workLimit, probeCap);
  const { grid } = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(grid, puzzle.width, puzzle.height));
}
