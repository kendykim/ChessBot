import chess

class ChessBoard:
    def __init__(self, fen=None):
        self.board = chess.Board(fen) if fen else chess.Board()
        

    def getBoard(self):
        return self.board  

    def makeMove(self, move):
        self.board.push_uci(move.lower())
    def getPiece(self, field):
        return str(self.board.piece_at(chess.parse_square(field)))

    def getFen(self):
        return self.board.fen()
