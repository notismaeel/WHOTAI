from whotmodel import *
import random
from pathlib import Path

def nextplay(cards, card):
  """
  Return a playable card tuple from `cards` for the current `card` on table,
  or None if player must draw ("go market").

  Notes:
  - We intentionally do NOT implement special WHOT action rules here.
  - WHOT card ('whot', 20) is treated as a wild card (playable on anything).
  """
  if not isinstance(card, tuple) or len(card) != 2:
    return None

  shape, num = card
  for i in cards:
    if not isinstance(i, tuple) or len(i) != 2:
      continue
    if i[0] == 'whot':
      return i
    if shape == 'whot':
      return i
    if i[0] == shape or i[1] == num:
      return i

  return None
 
class Log:
   def __init__(self,file):
      self.file = open(file,'a')
      pass

   def log(self,data):
      self.file.write(data)
      
class Player:
    def __init__(self,name,cards,deck):
        self.name = name
        self.cards = cards
        self.deck = deck
    def play(self,model,hand,played):
        return model.predict(hand,played)

    def setcards(self,cards):
       self.cards = cards

    
class Simulate:
    def __init__(self,players:list[Player],deck,logger:Log,objectspath={'model':'whotmodel','tokens':'whottoken'}) -> None:
        self.model = PostTrainedWhotAI(objectspath['model'],objectspath['tokens'])
        self.players = players
        self.deck = deck
        self.logger = logger

    def _refill_deck_if_needed(self, discard_pile, keep_card=None):
       # If deck is empty, recycle discard pile back into deck.
       if len(self.deck) > 0:
          return

       if keep_card is not None:
          discard_pile = [c for c in discard_pile if c != keep_card]

       if len(discard_pile) == 0:
          return

       random.shuffle(discard_pile)
       self.deck.extend(discard_pile)
       discard_pile.clear()

    def _draw_one(self, discard_pile, keep_card=None):
       self._refill_deck_if_needed(discard_pile, keep_card=keep_card)
       if len(self.deck) == 0:
          return None
       return self.deck.pop(0)

    def run(self):
       win = False
       winner = ''
       discard_pile = []
       cardplayed = self._draw_one(discard_pile)
       if cardplayed is None:
          print("No cards available to start the game.")
          return

       turns = 0
       max_turns = 5000
       while win==False:
          turns += 1
          if turns >= max_turns:
             print("Reached max turns; ending simulation to avoid infinite loop.")
             return

          for i in range(len(self.players)):
             player = self.players[i]
             if len(player.cards)==0:
                
                winner = player.name
                print(player.name,'won')

                win = True
                
                break

     
             cardplayed1 = nextplay(player.cards, cardplayed)
             #cardplayed1 = player.play(self.model,[" ".join([str(_) for _ in card]) for card in player.cards],str(",".join([str(_) for _ in cardplayed]).replace(","," ")))
             if cardplayed1 is None:
                print('go market', 'fff')
             else:
                print(cardplayed1,'fff')
             logdata =f"""{player.name} With Deck {player.cards} played {cardplayed1 } on action card {cardplayed}"""
             print(logdata)
             self.logger.log(logdata)
             if cardplayed1 is None:
                drawn = self._draw_one(discard_pile, keep_card=cardplayed)
                if drawn is None:
                   print("Deck and discard pile are empty. Ending simulation.")
                   return
                player.cards.append(drawn)
             else:
                # Move previous table card to discard pile, then update table card.
                discard_pile.append(cardplayed)
                player.cards.remove(cardplayed1)
                cardplayed = cardplayed1



    def get_cards(self,n:int):
        cards =[]
        for _ in range(n):
           n = self.deck[_]
           cards.append(n)
           self.deck.remove(n)
        return cards



class Data:
    circles = [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14]
    triangles = [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14]
    crosses = [1, 2, 3, 5, 7, 10, 11, 13, 14]
    squares = [1, 2, 3, 5, 7, 10, 11, 13, 14]
    stars = [1, 2, 3, 4, 5, 7, 8]
    whots = [20, 20, 20, 20]
    stores = {
    'circle': circles,
    'triangle': triangles,
    'cross': crosses,
    'square': squares,
    'star': stars,
    'whot': whots
}
    def __init__(self):
        self.deck=[(i,j) for i in list(self.stores.keys()) for j in self.stores[i]]

   
    def share(self,n):
         random.shuffle(self.deck)
         cards = []
         for i in range(n):
          #  print(n)
          #  print(n*4,(n+1)*4)
           cards.append(self.deck[i*4:(i+1)*4])
         for _ in cards:
           for __ in _:
            self.deck.remove(__)
         return cards
 
   
PROJECT_ROOT = Path(__file__).resolve().parents[1]
logs = Log(str(PROJECT_ROOT / 'simulation1.log'))

WHOTPACK = Data()
teddyscards,tylerscard = WHOTPACK.share(2)
teddy = Player(name='Teddy',cards=teddyscards,deck=WHOTPACK.deck)
tyler =  Player(name='Tyler',cards=tylerscard,deck=WHOTPACK.deck)
sim = Simulate(
   players=[teddy, tyler],
   deck=WHOTPACK.deck,
   logger=logs,
   objectspath={
      'model': str(PROJECT_ROOT / 'objects' / 'whotmodel'),
      'tokens': str(PROJECT_ROOT / 'objects' / 'whottokens'),
   },
)
sim.run()