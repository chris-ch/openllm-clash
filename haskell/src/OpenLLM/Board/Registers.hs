-- | The registers through which the processor controls the model. Addresses are in bytes; all accesses are 32 bits.
-- Their addresses are in "OpenLLM.Board.RegisterMap".
--
-- With the writing option, the chip goes on after the pass on its own: it chooses the next token, writes it to the
-- answer, and runs the model on it, until a stop token, the limit or the end of the context.
module OpenLLM.Board.Registers
  ( registers
  ) where

import Clash.Prelude
import Data.Maybe (isJust)
import OpenLLM.Board.Axi
import OpenLLM.Board.MemoryPorts (Page, PortErrors(..))
import OpenLLM.Board.RegisterBus (registerBus)
import OpenLLM.Board.RegisterMap
  (extraBit, finishedBit, haltBit, identification, newsBit, startBit, validBit, version, wantedBit, wordAddress, writingBit)
import qualified OpenLLM.Board.RegisterMap as Map
import OpenLLM.Candidates (Candidate(..), Token)
import OpenLLM.Sampler (Request(..), Settings(..), nextRandom, sampler)
import OpenLLM.Transformer.Layout (contextLength, layerCount)
import OpenLLM.Transformer.Transformer (Candidates, Lane, Start(..))

data Options = Options
  { layerOption   :: Unsigned 5
  , extraOption   :: Lane
  , wantedOption  :: Bool
  , writingOption :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

-- | Counts tokens of the answer, up to the context length.
type Count = Unsigned 14

registers
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom LiteIn
  -> Signal dom Bool                        -- ^ the model is busy
  -> Signal dom Bool                        -- ^ the model takes a beat from memory
  -> Signal dom PortErrors
  -> Signal dom Candidates
  -> ( Signal dom LiteOut
     , Signal dom (Maybe Start)
     , Signal dom Page
     , Signal dom Bool )                    -- ^ interrupt: finished, or a new token in the answer
registers bus busy taken errors best = (answer, start, image, register False ((||) <$> finished <*> news))
 where
  (answer, written, readAt) = registerBus bus value
  field :: NFDataX a => Map.Register -> a -> (BitVector 32 -> a) -> Signal dom a
  field picker initial from = r
   where r = register initial ((\w old -> case w of { Just (a, v) | a == wordAddress picker -> from v; _ -> old }) <$> written <*> r)
  writes :: Map.Register -> Int -> Signal dom Bool
  writes picker place = (\case { Just (a, v) -> a == wordAddress picker && testBit v place; _ -> False }) <$> written

  -- Four registers in a row, from a multiple of 4.
  group :: NFDataX a => Map.Register -> a -> (BitVector 32 -> a) -> Signal dom (Vec 4 a)
  group picker initial from = r
   where r = register (repeat initial) ((\w old -> case w of
           Just (a, v) | inGroup picker a -> replace (laneOf a) (from v) old
           _ -> old) <$> written <*> r)
  inGroup picker a = slice d9 d2 a == slice d9 d2 (wordAddress picker)
  laneOf a = unpack (slice d1 d0 a) :: Lane

  tokens = group Map.Tokens 0 (unpack . truncateB) :: Signal dom (Vec 4 Token)
  stops = group Map.Stops Nothing (\v -> if testBit v validBit then Just (unpack (truncateB v)) else Nothing) :: Signal dom (Vec 4 (Maybe Token))
  position' = field Map.Position 0 (unpack . truncateB) :: Signal dom (Unsigned 13)
  options = field Map.Options (Options (fromIntegral layerCount) 0 True False)
    (\v -> Options (unpack (slice d12 d8 v)) (unpack (truncateB (v `shiftR` extraBit))) (testBit v wantedBit) (testBit v writingBit))
  image = field Map.Image 0 (unpack . truncateB) :: Signal dom Page
  limit' = field Map.Limit 0 (unpack . truncateB) :: Signal dom Count
  settings' = field Map.Sampling (Settings 0 0) (\v -> Settings (unpack (slice d15 d0 v)) (unpack (slice d31 d16 v)))
  taken' = field Map.Taken 0 (unpack . truncateB) :: Signal dom Count

  -- A start by the processor, ignored while the model or the writing is busy. The model reports busy from the cycle
  -- after the start.
  ordered = (\s a l -> s && not (a || l)) <$> writes Map.Control startBit <*> active <*> looping
  outside = register Nothing ((\o t p n -> if o then Just (Start t (extraOption n) p (wantedOption n || writingOption n) (layerOption n)) else Nothing)
                              <$> ordered <*> tokens <*> position' <*> options)
  begins = isJust <$> outside
  start = register Nothing again `orElse` outside
  orElse a b = (\x y -> maybe y Just x) <$> a <*> b

  active = register False ((\o g a s b was -> o || isJust g || (a && (isJust s || b || not was)))
                           <$> ordered <*> again <*> active <*> start <*> busy <*> begun)
  begun = register False ((\a b e -> a && (b || e)) <$> active <*> busy <*> begun)
  ended = (\a b e -> a && e && not b) <$> active <*> busy <*> begun

  -- The writing on its own. After each pass the chip waits for room in the answer, then chooses.
  looping = register False ((\o n d l -> (o && writingOption n) || (l && not d)) <$> ordered <*> options <*> done <*> looping)
  halting = register False ((\b h o -> not b && (h || o)) <$> begins <*> writes Map.Control haltBit <*> halting)
  lane = register 0 ((\b n g l -> if b then extraOption n else if isJust g then 0 else l) <$> begins <*> options <*> again <*> lane)
  following = register 0 ((\b p n g f -> if b then resize p + resize (extraOption n) + 1 else if isJust g then f + 1 else f)
                          <$> begins <*> position' <*> options <*> again <*> following) :: Signal dom Count
  count = register 0 ((\b c x -> if b then 0 else if isJust c then x + 1 else x) <$> begins <*> chosen <*> count) :: Signal dom Count
  holding = register False ((\e l r q h -> (e && l) || (h && not (isJust r || q))) <$> ended <*> looping <*> request <*> giving <*> holding)
  giving = (\h s c l -> h && (s || c == l)) <$> holding <*> halting <*> count <*> limit'
  room = (\c t -> c - t < fromIntegral answerSize) <$> count <*> taken'
  request = (\h q r b l s x -> if h && not q && r then Just (Request (b !! l) s (unpack (slice d31 d16 (nextRandom x)))) else Nothing)
            <$> holding <*> giving <*> room <*> best <*> lane <*> settings' <*> seed
  chosen = sampler request
  ending = (\c s n l f h -> case c of
    Just t -> elem (Just t) s || n + 1 == l || f == fromIntegral contextLength || h
    Nothing -> False) <$> chosen <*> stops <*> count <*> limit' <*> following <*> halting
  again = (\c e f n -> case c of
    Just t | not e -> Just (Start (t :> 0 :> 0 :> 0 :> Nil) 0 (truncateB f) True (layerOption n))
    _ -> Nothing) <$> chosen <*> ending <*> following <*> options
  done = (||) <$> giving <*> ending
  drawing = isJust <$> request

  seed = register 1 ((\w r x -> case w of
    Just (a, v) | a == wordAddress Map.Seed -> if v == 0 then 1 else v
    _ | r -> nextRandom x
    _ -> x) <$> written <*> drawing <*> seed)

  answerSize = 512 :: Int
  reply = blockRam (repeat 0 :: Vec 512 Token) ((\a -> unpack (slice d8 d0 a) :: Unsigned 9) <$> readAt)
                   ((\c x -> fmap (truncateB c :: Unsigned 9,) x) <$> count <*> chosen)
  replyWord = register 0 reply

  finished = register False ((\b e l d w old -> if
    | (e && not l) || d -> True
    | b                 -> False
    | otherwise         -> old && not (clears w finishedBit)) <$> begins <*> ended <*> looping <*> done <*> written <*> finished)
  news = register False ((\b c w old -> if
    | isJust c -> True
    | b        -> False
    | otherwise -> old && not (clears w newsBit)) <$> begins <*> chosen <*> written <*> news)
  clears w place = case w of { Just (a, v) -> a == wordAddress Map.Status && testBit v place; _ -> False }

  counter :: Signal dom Bool -> Signal dom (Unsigned 32)
  counter event = n where n = register 0 ((\s e v -> if s then 0 else if e then v + 1 else v) <$> begins <*> event <*> n)
  working = (||) <$> active <*> looping
  cycles = counter working
  beats = counter (register False taken)

  -- First the place in all lists, then the list. The first list starts at word 64.
  fromEach = register (repeat Nothing) ((\a -> map (\l -> padded l !! (unpack (slice d5 d1 a) :: Unsigned 5))) <$> readAt <*> best)
  candidate = register Nothing ((\a c -> c !! (unpack (slice d7 d6 a) - 1 :: Lane)) <$> readAt <*> fromEach) :: Signal dom (Maybe Candidate)
  padded :: Vec 20 (Maybe Candidate) -> Vec 32 (Maybe Candidate)
  padded l = l ++ repeat Nothing
  plain = register 0 ((\a t p n i y (PortErrors r w) f e k b s m x c u o' ->
    if | a == wordAddress Map.Identification -> identification
       | a == wordAddress Map.Version        -> version
       | a == wordAddress Map.Status         -> 0 ++# pack e ++# pack w ++# pack r ++# pack f ++# pack y  -- in the order of the bits
       | inGroup Map.Tokens a                -> zeroExtend (pack (t !! laneOf a))
       | a == wordAddress Map.Position       -> zeroExtend (pack p)
       | a == wordAddress Map.Options        -> 0 ++# pack (extraOption n) ++# (0 :: BitVector 3) ++# pack (layerOption n)
                                                  ++# (0 :: BitVector 6) ++# pack (writingOption n) ++# pack (wantedOption n)
       | a == wordAddress Map.Image          -> zeroExtend (pack i)
       | a == wordAddress Map.Cycles         -> pack k
       | a == wordAddress Map.Beats          -> pack b
       | a == wordAddress Map.Limit          -> zeroExtend (pack m)
       | a == wordAddress Map.Sampling       -> pack (share s) ++# pack (scale s)
       | a == wordAddress Map.Seed           -> x
       | a == wordAddress Map.Written        -> zeroExtend (pack c)
       | a == wordAddress Map.Taken          -> zeroExtend (pack u)
       | inGroup Map.Stops a                 -> maybe 0 (\o -> 1 ++# (0 :: BitVector 13) ++# pack o) (o' !! laneOf a)
       | otherwise -> 0)
    <$> readAt <*> tokens <*> position' <*> options <*> image <*> working <*> errors <*> finished <*> news <*> cycles <*> beats
    <*> settings' <*> limit' <*> seed <*> count <*> taken' <*> stops) :: Signal dom (BitVector 32)
  value = (\a v c y -> if
    | testBit a 9 -> zeroExtend (pack y)
    | a < wordAddress Map.Candidates || a >= wordAddress Map.Candidates + 256 -> v
    | otherwise -> case c of
        Nothing -> 0
        Just (Candidate t l) | testBit a 0 -> pack (resize l :: Signed 32)
                             | otherwise   -> 1 ++# (0 :: BitVector 13) ++# pack t) <$> readAt <*> plain <*> candidate <*> replyWord
