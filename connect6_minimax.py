
import time
import numpy as np


class SearchTimeout(Exception):
    pass


class MinimaxAgent:
    """
    Turn-aware Connect Six Minimax agent.

    Features:
    - Alpha-Beta pruning
    - Iterative deepening
    - Transposition table
    - Tactical move ordering
    - Threat-aware heuristic evaluation
    - Candidate move reduction
    - Time-limited search

    Compatible with the notebook's play_match(game) interface.
    """

    WIN_SCORE = 1_000_000_000
    INF = float("inf")

    def __init__(
        self,
        depth=2,
        radius=2,
        max_candidates=12,
        time_limit=3.0,
    ):
        self.max_depth = depth
        self.radius = radius
        self.max_candidates = max_candidates
        self.time_limit = time_limit

        self.nodes_searched = 0
        self.cutoffs = 0
        self.transposition_table = {}
        self.start_time = 0
        self.deadline = 0

        self.best_move = None
        self.root_player = 1
        self.completed_depth = 0

    def __call__(self, game):
        self.completed_depth = 0
        if game.is_over:
            return None

        self.root_player = game.current_player
        self.nodes_searched = 0
        self.cutoffs = 0
        self.transposition_table.clear()

        self.start_time = time.perf_counter()
        self.deadline = self.start_time + self.time_limit

        self.best_move = self.get_fallback_move(game)
        if self.best_move is None:
            return None

        try:
            candidates = self.get_candidate_moves(game)
        except SearchTimeout:
            return self.best_move

        if not candidates:
            return self.best_move
        self.best_move = candidates[0]

        # Iterative deepening: retain the best result from
        # the deepest fully completed search.
        for depth in range(1, self.max_depth + 1):
            try:
                move = self.search_root(game, depth)
                if move is not None:
                    self.best_move = move
                    self.completed_depth = depth
            except SearchTimeout:
                break

        return self.best_move

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    @staticmethod
    def get_fallback_move(game):
        empty = np.argwhere(game.board == 0)
        if len(empty) == 0:
            return None

        center = np.array([game.size // 2, game.size // 2])
        distances = np.sum((empty - center) ** 2, axis=1)
        row, col = empty[int(np.argmin(distances))]
        return int(row), int(col)

    @staticmethod
    def clone_game(game):
        child = game.__class__.__new__(game.__class__)
        child.__dict__ = game.__dict__.copy()
        child.board = game.board.copy()
        return child

    @staticmethod
    def check_win(board, row, col, win_len):
        player = board[row, col]
        size = board.shape[0]

        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            count = 1

            for direction in (1, -1):
                r = row + direction * dr
                c = col + direction * dc

                while (
                    0 <= r < size
                    and 0 <= c < size
                    and board[r, c] == player
                ):
                    count += 1
                    r += direction * dr
                    c += direction * dc

            if count >= win_len:
                return True

        return False

    def get_candidate_moves(self, game):
        board = game.board
        size = game.size
        player = game.current_player
        opponent = -player

        empty = board == 0
        occupied = ~empty

        if not occupied.any():
            return [(size // 2, size // 2)]

        r = self.radius
        padded = np.pad(occupied, r)
        nearby = np.zeros_like(occupied)

        for dr in range(2 * r + 1):
            self.check_time()
            for dc in range(2 * r + 1):
                nearby |= padded[dr:dr + size, dc:dc + size]

        positions = list(zip(*np.where(empty & nearby)))

        if not positions:
            positions = list(zip(*np.where(empty)))

        # Detect immediate winning moves and opponent threats.
        winning = []
        blocking = []

        for row, col in positions:
            self.check_time()
            board[row, col] = player
            own_win = self.check_win(board, row, col, game.win_len)
            board[row, col] = 0

            if own_win:
                winning.append((row, col))
                continue

            board[row, col] = opponent
            enemy_win = self.check_win(board, row, col, game.win_len)
            board[row, col] = 0

            if enemy_win:
                blocking.append((row, col))

        if winning:
            return [(int(row), int(col)) for row, col in winning]

        # Tactical moves must not be discarded by the candidate cap.
        scored = []

        for row, col in positions:
            self.check_time()
            score = self.evaluate_candidate(board, row, col, player, game.win_len)

            if (row, col) in blocking:
                score += 10_000_000

            scored.append((score, row, col))

        scored.sort(reverse=True)

        selected = list(blocking)

        for _, row, col in scored:
            move = (row, col)

            if move not in selected:
                selected.append(move)

            if len(selected) >= max(self.max_candidates, len(blocking)):
                break

        return [(int(row), int(col)) for row, col in selected]

    def evaluate_candidate(self, board, row, col, player, win_len):
        before = self.evaluate_local_windows(board, row, col, player, win_len)
        board[row, col] = player
        try:
            after = self.evaluate_local_windows(board, row, col, player, win_len)
        finally:
            board[row, col] = 0
        return after - before

    @staticmethod
    def evaluate_local_windows(board, row, col, player, win_len):
        opponent = -player
        size = board.shape[0]
        weights = [0, 2, 15, 120, 1200, 18000, 1000000]
        total = 0

        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for offset in range(win_len):
                start_r = row - offset * dr
                start_c = col - offset * dc
                end_r = start_r + (win_len - 1) * dr
                end_c = start_c + (win_len - 1) * dc
                if not (0 <= start_r < size and 0 <= start_c < size and
                        0 <= end_r < size and 0 <= end_c < size):
                    continue

                cells = [
                    board[start_r + i * dr, start_c + i * dc]
                    for i in range(win_len)
                ]
                own = cells.count(player)
                enemy = cells.count(opponent)
                if (own and enemy) or (own == 0 and enemy == 0):
                    continue

                before_r = start_r - dr
                before_c = start_c - dc
                after_r = end_r + dr
                after_c = end_c + dc
                open_ends = int(
                    0 <= before_r < size and 0 <= before_c < size and
                    board[before_r, before_c] == 0
                ) + int(
                    0 <= after_r < size and 0 <= after_c < size and
                    board[after_r, after_c] == 0
                )

                value = weights[max(own, enemy)]
                if open_ends == 2:
                    value *= 1.5
                elif open_ends == 0:
                    value *= 0.5
                total += value if own else -value * 1.15

        return total

    def evaluate_board(self, board, player, win_len):
        """
        Evaluate contiguous winning windows from the root player's
        perspective. Open patterns receive higher scores.
        """
        opponent = -player
        size = board.shape[0]

        weights = [0, 2, 15, 120, 1200, 18000, 1000000]
        total = 0

        directions = ((0, 1), (1, 0), (1, 1), (1, -1))

        for dr, dc in directions:
            for row in range(size):
                for col in range(size):
                    end_r = row + (win_len - 1) * dr
                    end_c = col + (win_len - 1) * dc

                    if not (
                        0 <= end_r < size
                        and 0 <= end_c < size
                    ):
                        continue

                    cells = [
                        board[row + i * dr, col + i * dc]
                        for i in range(win_len)
                    ]

                    own = cells.count(player)
                    enemy = cells.count(opponent)

                    if own and enemy:
                        continue

                    if own == 0 and enemy == 0:
                        continue

                    # Count open endpoints.
                    before_r = row - dr
                    before_c = col - dc
                    after_r = end_r + dr
                    after_c = end_c + dc

                    open_ends = 0

                    if (
                        0 <= before_r < size
                        and 0 <= before_c < size
                        and board[before_r, before_c] == 0
                    ):
                        open_ends += 1

                    if (
                        0 <= after_r < size
                        and 0 <= after_c < size
                        and board[after_r, after_c] == 0
                    ):
                        open_ends += 1

                    count = max(own, enemy)
                    value = weights[count]

                    # Open patterns are more dangerous.
                    if open_ends == 2:
                        value *= 1.5
                    elif open_ends == 0:
                        value *= 0.5

                    if own:
                        total += value
                    else:
                        total -= value * 1.15

        return total

    def position_key(self, game, depth):
        return (
            game.board.tobytes(),
            game.current_player,
            game.stones_placed_this_turn,
            game.stones_needed_this_turn,
            depth,
            self.root_player,
        )

    def search_root(self, game, depth):
        alpha = -self.INF
        beta = self.INF
        best_score = -self.INF
        best_move = None

        moves = self.get_candidate_moves(game)

        for move in moves:
            self.check_time()

            child = self.clone_game(game)
            mover = child.current_player
            child.play_stone(*move)

            next_depth = depth
            if child.current_player != mover:
                next_depth -= 1

            score = self.minimax(
                child, next_depth, alpha, beta
            )

            if score > best_score:
                best_score = score
                best_move = move

            alpha = max(alpha, best_score)

        return best_move

    def minimax(self, game, depth, alpha, beta):
        self.nodes_searched += 1

        if self.nodes_searched % 8 == 0:
            self.check_time()

        if game.is_over:
            if game.winner == self.root_player:
                return self.WIN_SCORE
            if game.winner == -self.root_player:
                return -self.WIN_SCORE
            return 0

        if depth <= 0:
            return self.evaluate_board(
                game.board, self.root_player, game.win_len
            )

        key = self.position_key(game, depth)
        original_alpha = alpha
        original_beta = beta

        cached = self.transposition_table.get(key)

        if cached is not None:
            cached_score, flag, cached_move = cached

            if flag == "EXACT":
                return cached_score
            elif flag == "LOWER":
                alpha = max(alpha, cached_score)
            elif flag == "UPPER":
                beta = min(beta, cached_score)

            if alpha >= beta:
                return cached_score

        moves = self.get_candidate_moves(game)

        if not moves:
            return self.evaluate_board(
                game.board, self.root_player, game.win_len
            )

        # Search the cached best move first.
        if cached is not None and cached[2] in moves:
            moves.remove(cached[2])
            moves.insert(0, cached[2])

        maximizing = game.current_player == self.root_player

        if maximizing:
            best_score = -self.INF
            best_move = None

            for move in moves:
                self.check_time()

                child = self.clone_game(game)
                mover = child.current_player
                child.play_stone(*move)

                next_depth = depth
                if child.current_player != mover:
                    next_depth -= 1

                score = self.minimax(
                    child, next_depth, alpha, beta
                )

                if score > best_score:
                    best_score = score
                    best_move = move

                alpha = max(alpha, best_score)

                if beta <= alpha:
                    self.cutoffs += 1
                    break

        else:
            best_score = self.INF
            best_move = None

            for move in moves:
                self.check_time()

                child = self.clone_game(game)
                mover = child.current_player
                child.play_stone(*move)

                next_depth = depth
                if child.current_player != mover:
                    next_depth -= 1

                score = self.minimax(
                    child, next_depth, alpha, beta
                )

                if score < best_score:
                    best_score = score
                    best_move = move

                beta = min(beta, best_score)

                if beta <= alpha:
                    self.cutoffs += 1
                    break

        # Store the transposition result and its bound type.
        if best_score <= original_alpha:
            flag = "UPPER"
        elif best_score >= original_beta:
            flag = "LOWER"
        else:
            flag = "EXACT"

        self.transposition_table[key] = (
            best_score, flag, best_move
        )

        return best_score

    def get_stats(self):
        return {
            "nodes_searched": self.nodes_searched,
            "alpha_beta_cutoffs": self.cutoffs,
            "transposition_entries": len(self.transposition_table),
            "search_time_limit_s": self.time_limit,
            "completed_depth": self.completed_depth,
        }
