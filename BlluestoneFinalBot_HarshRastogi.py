import random
import time

my_id = None
connect_k = None
opponent_id = None

def init(isFirst: bool, connectK: int):
    """Initialize the bot with game parameters"""
    global my_id, connect_k, opponent_id
    connect_k = connectK
    my_id = 1 if isFirst else 2
    opponent_id = 2 if isFirst else 1

def next_move(board: list[list[int]]) -> int:
    """Select the best move using minimax with alpha-beta pruning and quick win/block heuristics"""
    rows = len(board)
    cols = len(board[0])
    valid_columns = [c for c in range(cols) if board[0][c] == 0]
    if not valid_columns:
        return 0

    # Heuristic: Win if possible
    for col in valid_columns:
        if can_win(board, col, my_id):
            return col
    # Heuristic: Block opponent's win
    for col in valid_columns:
        if can_win(board, col, opponent_id):
            return col

    # Iterative deepening minimax with alpha-beta and time management
    best_move = valid_columns[0]
    max_depth = 6
    start_time = time.time()
    time_limit = 0.85  # seconds, for safety buffer
    try:
        for depth in range(1, max_depth+1):
            if time.time() - start_time > time_limit:
                break
            move, score = minimax_alpha_beta(
                board, depth, -float('inf'), float('inf'), True, start_time, time_limit)
            if move is not None:
                best_move = move
            if score >= 10000:
                break
    except TimeoutError:
        pass  # fallback to best move found so far
    return best_move

def can_win(board, col, player_id):
    rows = len(board)
    row = -1
    for r in range(rows-1, -1, -1):
        if board[r][col] == 0:
            row = r
            break
    if row == -1:
        return False
    board[row][col] = player_id
    win = (
        check_direction(board, row, col, 1, 0, player_id) or
        check_direction(board, row, col, 0, 1, player_id) or
        check_direction(board, row, col, 1, 1, player_id) or
        check_direction(board, row, col, 1, -1, player_id)
    )
    board[row][col] = 0
    return win

def check_direction(board, row, col, dr, dc, player_id):
    rows = len(board)
    cols = len(board[0])
    count = 1
    # Forward direction
    r, c = row + dr, col + dc
    while 0 <= r < rows and 0 <= c < cols and board[r][c] == player_id:
        count += 1
        r += dr
        c += dc
    # Backward direction
    r, c = row - dr, col - dc
    while 0 <= r < rows and 0 <= c < cols and board[r][c] == player_id:
        count += 1
        r -= dr
        c -= dc
    return count >= connect_k

def minimax_alpha_beta(board, depth, alpha, beta, maximizing, start_time, time_limit):
    if time.time() - start_time > time_limit:
        raise TimeoutError()
    winner = check_winner(board)
    if winner == my_id:
        return None, 10000 + depth  # prefer faster wins
    if winner == opponent_id:
        return None, -10000 - depth
    if is_board_full(board):
        return None, 0
    if depth == 0:
        return None, evaluate_position(board, my_id)

    valid_columns = get_valid_columns(board)
    if not valid_columns:
        return None, 0
    valid_columns = order_moves(board, valid_columns)

    best_move = valid_columns[0]
    if maximizing:
        max_eval = -float('inf')
        for col in valid_columns:
            row = make_move(board, col, my_id)
            if row == -1:
                continue
            _, eval_score = minimax_alpha_beta(board, depth-1, alpha, beta, False, start_time, time_limit)
            board[row][col] = 0
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = col
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return best_move, max_eval
    else:
        min_eval = float('inf')
        for col in valid_columns:
            row = make_move(board, col, opponent_id)
            if row == -1:
                continue
            _, eval_score = minimax_alpha_beta(board, depth-1, alpha, beta, True, start_time, time_limit)
            board[row][col] = 0
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = col
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return best_move, min_eval

def evaluate_position(board, player_id):
    score = 0
    opponent = 2 if player_id == 1 else 1
    rows, cols = len(board), len(board[0])
    center_col = cols // 2
    # Center column bonus
    for row in range(rows):
        if board[row][center_col] == player_id:
            score += 3
        elif board[row][center_col] == opponent:
            score -= 3
    # Windows of connect_k
    for row in range(rows):
        for col in range(cols):
            if col + connect_k <= cols:
                window = [board[row][col + i] for i in range(connect_k)]
                score += evaluate_window(window, player_id)
            if row + connect_k <= rows:
                window = [board[row + i][col] for i in range(connect_k)]
                score += evaluate_window(window, player_id)
            if row + connect_k <= rows and col + connect_k <= cols:
                window = [board[row + i][col + i] for i in range(connect_k)]
                score += evaluate_window(window, player_id)
            if row + connect_k <= rows and col - connect_k >= -1:
                window = [board[row + i][col - i] for i in range(connect_k)]
                score += evaluate_window(window, player_id)
    return score

def evaluate_window(window, player_id):
    opponent = 2 if player_id == 1 else 1
    player_count = window.count(player_id)
    opponent_count = window.count(opponent)
    if player_count > 0 and opponent_count > 0:
        return 0
    score = 0
    if player_count == connect_k:
        score += 1000
    elif player_count == connect_k - 1:
        score += 50
    elif player_count == connect_k - 2:
        score += 10
    elif player_count > 0:
        score += 2
    if opponent_count == connect_k:
        score -= 1000
    elif opponent_count == connect_k - 1:
        score -= 50
    elif opponent_count == connect_k - 2:
        score -= 10
    elif opponent_count > 0:
        score -= 2
    return score

def check_winner(board):
    rows, cols = len(board), len(board[0])
    for row in range(rows):
        for col in range(cols):
            if board[row][col] != 0:
                p = board[row][col]
                for dr, dc in [(0,1),(1,0),(1,1),(1,-1)]:
                    if check_line(board, row, col, dr, dc, p):
                        return p
    return None

def check_line(board, row, col, dr, dc, player):
    rows, cols = len(board), len(board[0])
    for i in range(connect_k):
        r, c = row + i*dr, col + i*dc
        if r < 0 or r >= rows or c < 0 or c >= cols or board[r][c] != player:
            return False
    return True

def is_board_full(board):
    return all(board[0][c] != 0 for c in range(len(board[0])))

def get_valid_columns(board):
    return [c for c in range(len(board[0])) if board[0][c] == 0]

def make_move(board, col, player_id):
    rows = len(board)
    for row in range(rows-1, -1, -1):
        if board[row][col] == 0:
            board[row][col] = player_id
            return row
    return -1

def order_moves(board, valid_columns):
    cols = len(board[0])
    center = cols // 2
    return sorted(valid_columns, key=lambda x: abs(x - center))
