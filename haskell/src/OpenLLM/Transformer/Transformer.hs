-- | The complete model for one token: runs the program of "OpenLLM.Transformer.Program" on one shared engine, one
-- attention unit, one vector unit and one INT8 converter.
--
-- > memory -> engine -> collector -> wide memory -> vector unit -> hidden state, wide memory
-- >    \--> constants ------------------------------^          \-> INT8 converter -> engine vectors, K and V in DRAM
--
-- Results of a matrix come out of the engine one by one and are collected in groups of 4. Then:
--
-- * Q, K, V and gate go to the wide memory.
-- * Up is multiplied by SiLU(gate) at once, and becomes the next activation vector.
-- * Output and down are added to the hidden state at once.
-- * The output projection, which uses the embedding matrix again, goes to the list of candidates.
module OpenLLM.Transformer.Transformer
  ( Start(..), Write(..), Memory(..), Requests(..), transformer, transformerTop
  ) where

import Clash.Prelude
import Data.Maybe (isJust, fromMaybe)
import OpenLLM.Arithmetic (flagDelay, delayLine, roundingShifter, saturated)
import OpenLLM.AttentionHead (HeadBeat(..), attentionHead)
import OpenLLM.Candidates
import OpenLLM.Engine.Engine (Beat, Mode(KeyQuery), Row(Row), engine)
import qualified OpenLLM.Engine.Engine as Engine
import OpenLLM.Engine.Rescaler (rescaler)
import OpenLLM.Transformer.Layout
import OpenLLM.Transformer.Program
import OpenLLM.Transformer.Reader
import OpenLLM.Quantiser (Scale(..), quantiser)
import OpenLLM.Scores (KeyScale(KeyScale))
import qualified OpenLLM.VectorUnit as V

data Start = Start
  { input    :: Token
  , position :: Unsigned 13
  , wanted   :: Bool        -- ^ compute the candidates for the next token
  , layers   :: Unsigned 5  -- ^ 28, or less for tests
  } deriving (Generic, NFDataX, Show, Eq)

-- | Place in the hidden state, in groups of 4 elements.
type HiddenPlace = Unsigned 9

type WidePlace = Unsigned 11

type Values = Vec 4 (Signed 32)

data Write = Write
  { place :: Address
  , bytes :: BitVector 64  -- ^ which bytes to write, lowest bit first
  , beat  :: Beat
  } deriving (Generic, NFDataX, Show, Eq)

-- | What the memory tells the model.
data Memory dom = Memory
  { burstAccepted :: Signal dom Bool
  , incoming      :: Signal dom (Maybe Beat)  -- ^ stays until it is taken
  , writeAccepted :: Signal dom Bool
  , written       :: Signal dom Bool          -- ^ all accepted writes are visible to reads
  }

data Requests dom = Requests
  { burst        :: Signal dom (Maybe Burst)  -- ^ stays until it is accepted
  , taken        :: Signal dom Bool           -- ^ the incoming beat is used in this cycle
  , writeRequest :: Signal dom (Maybe Write)  -- ^ stays until it is accepted
  }

data Stage = Idle | Preparing (Index 5) | Running
  deriving (Generic, NFDataX, Show, Eq)

transformer
  :: forall dom. HiddenClockResetEnable dom
  => Shape
  -> Signal dom (Maybe Start)                      -- ^ ignored while busy
  -> Memory dom
  -> ( Signal dom Bool                             -- ^ busy
     , Signal dom (Vec 20 (Maybe Candidate))       -- ^ for the next token, once no longer busy
     , Requests dom )
transformer shape start memory = (busy, best, Requests{burst = bursts, taken = taken', writeRequest = writes})
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  number :: Num a => Int -> a
  number = fromIntegral

  -- ---------------------------------------------------------------------------------------------------------
  -- Sequencer

  stage :: Signal dom Stage
  stage = register Idle (nextStage <$> stage <*> start <*> instruction <*> request <*> done)
  nextStage Idle s _ _ _ = if isJust s then Preparing 0 else Idle
  nextStage (Preparing i) _ ins r _
    | i /= maxBound = Preparing (i + 1)
    | otherwise = case ins of
        ProgramEnd      -> Idle
        OptionalEnd     -> if wanted r then Preparing 0 else Idle
        EachQueryHead _ -> Preparing 0
        EachKVHead _    -> Preparing 0
        EachLayer _     -> Preparing 0
        _               -> Running
  nextStage Running _ _ _ d = if d then Preparing 0 else Running

  busy = (/= Idle) <$> stage
  running = (== Running) <$> stage
  decided = (== Preparing maxBound) <$> stage
  instructionStart = register False ((\d i -> d && (case i of { ProgramEnd -> False; EachQueryHead _ -> False; EachKVHead _ -> False; EachLayer _ -> False; OptionalEnd -> False; _ -> True }))
                          <$> decided <*> instruction)

  request = pipe (Start 0 0 False 1) ((\st s old -> case (st, s) of { (Idle, Just new) -> new; _ -> old }) <$> stage <*> start <*> request)

  -- Instruction, head, layer.
  counters :: Signal dom (Unsigned 6, Unsigned 4, Unsigned 5)
  counters = register (0, 0, 0) (nextCounters <$> stage <*> decided <*> ((&&) <$> running <*> done) <*> instruction <*> (layers <$> request) <*> counters)
  nextCounters Idle _ _ _ _ _ = (0, 0, 0)
  nextCounters _ ok d ins n' (pc, h, l) = case ins of
    EachQueryHead back | ok -> loopCounters back (2 * kvHeads shape)
    EachKVHead back    | ok -> loopCounters back (kvHeads shape)
    EachLayer back | ok     -> if l == n' - 1 then (pc + 1, 0, l) else (back, 0, l + 1)
    OptionalEnd | ok        -> (pc + 1, h, l)
    _ | d                   -> (pc + 1, h, l)
      | otherwise -> (pc, h, l)
   where
    loopCounters back n = if h == number (n - 1) then (pc + 1, 0, l) else (back, h + 1, l)
  headNumber = (\(_, h, _) -> h) <$> counters
  layerNumber = (\(_, _, l) -> l) <$> counters

  instruction :: Signal dom Instruction
  instruction = pipe ProgramEnd (asyncRom program . (\(pc, _, _) -> pc) <$> counters)

  instructionFlag f = pipe False (f <$> instruction) :: Signal dom Bool
  multiplying = instructionFlag (\case { MatrixProduct _ -> True; _ -> False })
  attending = instructionFlag (== HeadAttention)
  loading = instructionFlag (\case { Load _ -> True; _ -> False })

  -- What the elements go through. Also set for the matrices whose results go straight to the vector unit.
  route :: Signal dom (Step, Source, Target, Span)
  route = pipe (Transfer, FromHidden, Nowhere, WholeModel) (routeOf <$> instruction)
   where
    routeOf (Elementwise s a b c)  = (s, a, b, c)
    routeOf (MatrixProduct Up)     = (Transfer, FromWide, ToActivations, WholeModel)
    routeOf (MatrixProduct Output) = (Transfer, FromHidden, ToHidden, WholeModel)
    routeOf (MatrixProduct Down)   = (Transfer, FromHidden, ToHidden, WholeModel)
    routeOf _                      = (Transfer, FromHidden, Nowhere, WholeModel)
  stepOf = (\(s, _, _, _) -> s) <$> route
  source = (\(_, s, _, _) -> s) <$> route
  target = (\(_, _, t, _) -> t) <$> route
  oneHead = (\(_, _, _, s) -> s == OneHead) <$> route
  -- Q, K, V and gate.
  collecting = instructionFlag (\case { MatrixProduct Query -> True; MatrixProduct Key -> True; MatrixProduct Value -> True; MatrixProduct Gate -> True; _ -> False })
  gating = instructionFlag (== MatrixProduct Up)

  -- First group of the current head in the wide memory.
  base = pipe 0 ((\one h -> if one then unpack (0 ++# pack h ++# (0 :: BitVector 5)) else 0) <$> oneHead <*> headNumber) :: Signal dom WidePlace

  finished = pipe False  -- one cycle for the last write to reach its memory
  done = finished (foldr1 (\a b -> (||) <$> a <*> b)
    (loaded :> measured :> vectorWritten :> stored :> collectedAll :> flushed :> attended :> embedded :> scored :> Nil))

  -- ---------------------------------------------------------------------------------------------------------
  -- Reading from DRAM

  layerAt :: Signal dom Address
  layerAt = delayLine d3 0 ((\l -> number layersAt + resize (mul l (number (layerStride shape) :: Unsigned 20))) <$> layerNumber)

  -- KV head, counted over all layers.
  block :: Signal dom (Unsigned 8)
  block = pipe 0 ((\l g -> truncateB (mul l (number (kvHeads shape) :: Unsigned 4)) + resize g) <$> layerNumber <*> headNumber)

  range :: Signal dom (Address, Unsigned 22)
  range = delayLine d2 (0, 1) (region <$> instruction)
  region ins = case ins of
    Load AttentionNormConstants -> picker AttentionNorm (normBeats shape)
    Load FeedNormConstants      -> picker FeedNorm (normBeats shape)
    Load HeadNormConstants      -> picker HeadNorms 17
    Load RotaryConstants        -> (0, 4)
    Load HeaderConstants        -> (number headerAt, 1)
    Load FinalNormConstants     -> (number finalNormAt, number (normBeats shape))
    EmbeddingLookup             -> (0, number (rowBeats Embedding))
    MatrixProduct Embedding     -> (number embeddingAt, number (matrixBeats shape Embedding))
    MatrixProduct m             -> matrix m
    _                           -> (0, 1)

  picker :: Part -> Int -> (Address, Unsigned 22)
  picker part n = (number (offset shape part), number n)

  -- Spelled out, so that all numbers are constants in the hardware.
  matrix m = case m of
    Query -> whole Query; Key -> whole Key; Value -> whole Value; Output -> whole Output
    Gate -> whole Gate; Down -> whole Down; Up -> whole Up; Embedding -> whole Embedding
  whole m = picker (Weights m) (matrixBeats shape m)

  rowBeats m = scaleBeats shape m + dataBeats shape m
  embeddingRow = delayLine d3 0 ((\r -> number embeddingAt + resize (mul (input r) (number (rowBeats Embedding) :: Unsigned 5))) <$> request) :: Signal dom Address

  start' = pipe 0 ((\ins l (o, _) r e -> case ins of
    Load RotaryConstants -> number rotaryAt + resize (position r) `shiftL` 2
    Load HeaderConstants -> o
    Load FinalNormConstants -> o
    MatrixProduct Embedding -> o
    EmbeddingLookup -> e
    _ -> l + o) <$> instruction <*> layerAt <*> range <*> request <*> embeddingRow) :: Signal dom Address
  job = (\enable ins a (_, n) b r -> if not enable then Nothing else case ins of
    HeadAttention   -> Just (Cache b (position r))
    Load _          -> Just (Range a n)
    EmbeddingLookup -> Just (Range a n)
    MatrixProduct _ -> Just (Range a n)
    _               -> Nothing) <$> instructionStart <*> instruction <*> start' <*> range <*> block <*> request
  bursts = reader job (burstAccepted memory)

  arriving = mux running (incoming memory) (pure Nothing)
  taken' = (\b l lr m a ar e er -> isJust b && ((l && lr) || m || (a && ar) || (e && er)))
           <$> arriving <*> loading <*> loadReady <*> multiplying <*> attending <*> cacheReady <*> embedding <*> embeddingReady

  -- ---------------------------------------------------------------------------------------------------------
  -- Constants: weights of the norms, cos and sin, exponents of the matrices

  isRotary = instructionFlag (== Load RotaryConstants)
  isHeads = instructionFlag (== Load HeadNormConstants)

  -- A beat is 4 groups of 32-bit values, or 8 groups of 16-bit values.
  loadCount :: Signal dom (Unsigned 8, Unsigned 3)
  loadCount = register (0, 0) (nextLoad <$> running <*> loading <*> arriving <*> isRotary <*> loadCount)
  nextLoad False _ _ _ _ = (0, 0)
  nextLoad _ True (Just _) rotary (n, i) = if i == (if rotary then 7 else 3) then (n + 1, 0) else (n, i + 1)
  nextLoad _ _ _ _ now = now
  loadReady = (\rotary (_, i) -> i == (if rotary then 7 else 3)) <$> isRotary <*> loadCount

  isHeader = instructionFlag (== Load HeaderConstants)
  isExponents = (\h e (n, _) -> e || (h && n == 16)) <$> isHeads <*> isHeader <*> loadCount
  loaded = (\t l (_, n) (i, _) -> t && l && i == resize (n - 1)) <$> taken' <*> loading <*> range <*> loadCount

  constantWrite = pipe Nothing (constantEntry <$> arriving <*> loading <*> isExponents <*> isRotary <*> isHeads <*> loadCount)
  constantEntry (Just b) True False rotary heads (n, i)
    | rotary    = Just (rotaryPlace + (resize n `shiftL` 3) + resize i, map (resize . halfword) (unpackLow (halves !! i) :: Vec 4 (BitVector 16)))
    | otherwise = Just ((if heads then headNormsPlace else 0) + (resize n `shiftL` 2) + resize i
                       , map unpack (unpackLow (quarters !! (truncateB i :: Unsigned 2)) :: Vec 4 (BitVector 32)))
   where
    halves = unpackLow b :: Vec 8 (BitVector 64)
    quarters = unpackLow b :: Vec 4 (BitVector 128)
    halfword v = unpack v :: Signed 16
  constantEntry _ _ _ _ _ _ = Nothing

  exponents :: Signal dom (Vec 8 (Signed 8))
  exponents = pipe (repeat 0) ((\e h t b old -> case b of
      Just v | e && t -> let new = map unpack (takeI (unpackLow v :: Vec 64 (BitVector 8)))
                         in if h then replace Embedding (head new) old else replace Embedding (old !! Embedding) new
      _ -> old) <$> isExponents <*> isHeader <*> taken' <*> arriving <*> exponents)

  constant = memoryOf d1024 constantPlace constantWrite
  constantPlace = (\s b i -> case s of { Normalisation w -> w + i; Rotation -> rotaryPlace + i; _ -> b }) <$> stepOf <*> pure 0 <*> (truncateB <$> issuePlace)

  -- ---------------------------------------------------------------------------------------------------------
  -- Embedding: one beat of group scales, then 32 groups of 4 weights per beat

  embedding = instructionFlag (== EmbeddingLookup)
  embeddingPlace :: Signal dom (Bool, WidePlace)
  embeddingPlace = register (False, 0) ((\active e b (ready', n) -> if not active then (False, 0) else if not (e && isJust b) then (ready', n) else if ready' then (True, n + 1) else (True, 0))
                                        <$> running <*> embedding <*> arriving <*> embeddingPlace)
  embeddingReady = (\(ok, n) -> not ok || (truncateB n :: Unsigned 5) == maxBound) <$> embeddingPlace
  embeddingGroup = (\active e b (ok, n) -> if active && e && ok && isJust b then Just (truncateB n) else Nothing)
                   <$> running <*> embedding <*> arriving <*> embeddingPlace :: Signal dom (Maybe HiddenPlace)
  -- A scale serves 8 groups of 4.
  embeddingScales :: Signal dom Beat
  embeddingScales = pipe 0 ((\b g (ok, n) old -> case b of
      Just v | not ok -> v
      _ | isJust g && (truncateB n :: Unsigned 3) == maxBound -> old `shiftR` 8
        | otherwise -> old) <$> arriving <*> embeddingGroup <*> embeddingPlace <*> embeddingScales)
  fourWeights = pipe (repeat 0) ((\b (_, n) -> map unpack (unpackLow ((unpackLow (fromMaybe 0 b) :: Vec 32 (BitVector 16)) !! (truncateB n :: Unsigned 5))))
                                 <$> arriving <*> embeddingPlace) :: Signal dom (Vec 4 (Signed 4))
  fourScale = pipe 0 ((\s -> bitCoerce (0 :: Bit, slice d7 d0 s)) <$> embeddingScales) :: Signal dom (Signed 9)
  embeddingShift = pipe 0 ((\es -> fromIntegral (negate (es !! Embedding))) <$> exponents) :: Signal dom (Unsigned 6)
  embeddingValues = bundle (map (\w -> roundingShifter ((\p -> resize p `shiftL` 16) <$> pipe 0 (mul <$> w <*> fourScale :: Signal dom (Signed 13)) :: Signal dom (Signed 31)) embeddingShift)
                                (unbundle fourWeights)) :: Signal dom Values
  embeddingWrite = (\g v -> (, v) <$> g) <$> foldl (\s _ -> register Nothing s) embeddingGroup (replicate d5 ()) <*> embeddingValues
  embedded = (\w -> fmap fst w == Just (number (modelSize shape `div` 4 - 1))) <$> embeddingWrite

  -- ---------------------------------------------------------------------------------------------------------
  -- Engine, its INT8 vectors and the attention unit

  -- Words 0 to 47 hold the activations. Words 48 to 63 hold Q: two words for each pair of query heads, with 64
  -- elements of each head in a word. The lower and the upper half of a word are separate memories.
  vectorWrite = pipe Nothing (bankWrite <$> target <*> headNumber <*> packed)
  bankWrite t h (Just (n, v)) = case t of
    ToActivations -> Just (testBit n 0, truncateB (n `shiftR` 1), v)
    ToQuery       -> Just (testBit h 0, 48 + (resize (h `shiftR` 1) `shiftL` 1) + truncateB n, v)
    _             -> Nothing
  bankWrite _ _ Nothing = Nothing
  bank upper = blockRamU NoClearOnReset d64 (const (errorX "vector not written")) vectorPlace
    (( \case
      Just (u, n, v) | u == upper -> Just (n, v)
      _ -> Nothing) <$> vectorWrite) :: Signal dom Beat
  vectorPlace = (\a g n -> if a then 48 + (resize g `shiftL` 1) + n else n) <$> attending <*> headNumber <*> engineCount :: Signal dom (Unsigned 6)
  vector = (\a b -> map unpack (unpackLow a) ++ map unpack (unpackLow b)) <$> bank False <*> bank True :: Signal dom (Vec 128 (Signed 8))

  shapeOfRow = pipe (Row KeyQuery 0 2) (rowOf <$> instruction)
  rowOf (MatrixProduct m) = Row Engine.Weights (number (scaleBeats shape wide)) (number (dataBeats shape wide))
   where wide = if m == Down then Down else Query
  rowOf _ = Row KeyQuery 0 2

  engineBeats = (\m b k -> if m then b else k) <$> multiplying <*> arriving <*> keys
  (engineCount, sums) = engine shapeOfRow engineBeats ((vector :> pure (repeat 0) :> Nil) :> Nil)
  sumA = head (head sums)

  -- K and V: scales travel ahead of 32 positions, and move down by one after each position.
  slots :: Signal dom (Unsigned 7, Unsigned 13)
  slots = register (0, 0) (nextSlot <$> attending <*> taken' <*> (position <$> request) <*> slots)
  nextSlot a t newest' (s, p)
    | not (a && t)                   = (s, p)
    | s == 0                         = (1, p)
    | testBit s 0                    = (s + 1, p)
    | p == newest'                   = (0, 0)
    | s == 64                        = (0, p + 1)
    | otherwise                      = (s + 1, p + 1)
  isScales = (== 0) . fst <$> slots
  headScales :: Signal dom Beat
  headScales = pipe 0 ((\a t s (n, _) b old -> case b of
      Just v | a && t && s -> v
      _ | a && t && not (testBit n 0) -> old `shiftR` 16
        | otherwise -> old) <$> attending <*> taken' <*> isScales <*> slots <*> arriving <*> headScales)
  cacheReady = (||) <$> isScales <*> attentionReady
  headBeats = (\a s (_, p) r w b -> case b of
      Just v | a && not s -> Just (HeadBeat (KeyScale (unpack (slice d10 d0 w)) (resize (unpack (slice d15 d11 w) :: Signed 5)) (p == 0) (p == position r)) v)
      _ -> Nothing) <$> attending <*> isScales <*> slots <*> request <*> headScales <*> arriving

  (attentionReady, keys, attention) = attentionHead queryPair headBeats (head sums)

  queryScales :: Signal dom (Vec 16 (Unsigned 16, Signed 6))
  queryScales = pipe (repeat (0, 0)) ((\s t h old -> case s of { Just (Scale m e) | t == ToQuery -> replace h (m, e) old; _ -> old })
                                      <$> converted <*> target <*> headNumber <*> queryScales)
  queryPair = pipe (repeat (0, 0)) ((\q g -> (unconcat d2 q :: Vec 8 (Vec 2 (Unsigned 16, Signed 6))) !! g) <$> queryScales <*> headNumber)

  -- Four results of both heads, then one write for each head.
  attentionGroups :: Signal dom (Vec 4 (Vec 2 (Signed 32)))
  attentionGroups = pipe (repeat (repeat 0)) ((\r old -> maybe old (\(_, v) -> old <<+ v) r) <$> attention <*> attentionGroups)
  full = pipe Nothing ((\case
    Just (i, _)
      | (fromIntegral i :: Unsigned 7) .&. 3 == 3
      -> Just
          (truncateB ((fromIntegral i :: Unsigned 7) `shiftR` 2) ::
              Unsigned 5)
    _ -> Nothing) <$> attention)
  attentionWrite = (\now next g vs before -> case (now, next) of
      (Just i, _) -> Just (placeOf g (0 :: Bit) i, map (!! (0 :: Index 2)) vs)
      (_, Just i) -> Just (placeOf g 1 i, map (!! (1 :: Index 2)) before)
      _ -> Nothing) <$> full <*> pipe Nothing full <*> headNumber <*> attentionGroups <*> pipe (repeat (repeat 0)) attentionGroups
  placeOf :: Unsigned 4 -> Bit -> Unsigned 5 -> WidePlace
  placeOf g h i = unpack (0 ++# (truncateB (pack g) :: BitVector 3) ++# pack h ++# pack i)
  attended = (== Just maxBound) <$> pipe Nothing full

  -- ---------------------------------------------------------------------------------------------------------
  -- Matrix results, in groups of 4

  activationScale = pipe (Scale 0 0) ((\s t old -> case s of { Just v | t == ToActivations -> v; _ -> old }) <$> converted <*> target <*> activationScale)
  matrixExponent = pipe 0 ((\ins es -> case ins of { MatrixProduct m -> es !! m; _ -> 0 }) <$> instruction <*> exponents)
  -- Logits have 8 fraction bits instead of 16.
  amount = pipe 0 ((\(Scale _ e) m l -> fromIntegral (extend e - m + (if l then 8 else 0))) <$> activationScale <*> matrixExponent <*> projecting) :: Signal dom (Unsigned 6)

  results = rescaler (mux multiplying sumA (pure Nothing)) ((\(Scale m _) -> m) <$> activationScale) amount
  resultCount = register 0 ((\active r n -> if not active then 0 else if isJust r then n + 1 else n) <$> running <*> results <*> resultCount) :: Signal dom Token
  four = pipe (repeat 0) ((\r old -> maybe old (old <<+) r) <$> results <*> four) :: Signal dom Values
  lastRow = pipe 0 ((\case { MatrixProduct m -> lastOf m; _ -> 0 }) <$> instruction) :: Signal dom WidePlace
  lastOf m = case m of
    Query -> groupsOf Query; Key -> groupsOf Key; Value -> groupsOf Value; Output -> groupsOf Output
    Gate -> groupsOf Gate; Down -> groupsOf Down; Up -> groupsOf Up
    Embedding -> 0
  groupsOf m = number (rows shape m `div` 4 - 1)
  collected = register Nothing ((\l r n -> if not l && isJust r && truncateB n == (3 :: Unsigned 2) then Just (truncateB (n `shiftR` 2)) else Nothing)
                                <$> projecting <*> results <*> resultCount) :: Signal dom (Maybe WidePlace)
  collectedAll = (\c k l -> c && k == Just l) <$> collecting <*> collected <*> lastRow

  projecting = instructionFlag (== MatrixProduct Embedding)
  best = candidates ((&&) <$> instructionStart <*> projecting)
                    ((\l r n -> if l then Candidate n . saturated <$> r else Nothing) <$> projecting <*> results <*> resultCount)
  scored = flagDelay d3 ((\l r n -> l && isJust r && n == number (vocabulary shape - 1)) <$> projecting <*> results <*> resultCount)

  -- ---------------------------------------------------------------------------------------------------------
  -- Vector unit and the memories around it

  -- Groups are counted out by a counter, or come from the collector.
  lastGroup = pipe 0 ((\one -> if one then 31 else number (modelSize shape `div` 4 - 1)) <$> oneHead) :: Signal dom WidePlace
  counting = register Nothing (nextGroup <$> instructionStart <*> instructionFlag (\case { Elementwise {} -> True; _ -> False }) <*> lastGroup <*> counting)
  nextGroup True True _ _ = Just 0
  nextGroup _ _ l (Just i) | i /= l = Just (i + 1)
  nextGroup _ _ _ _ = Nothing
  direct = (\m c k -> if m && not c then k else Nothing) <$> multiplying <*> collecting <*> collected
  issue = (\a b l r -> case (a, b) of
      (Just i, _) -> Just (i, i == l)
      (_, Just i) -> Just (i, i == r)
      _ -> Nothing) <$> counting <*> direct <*> lastGroup <*> lastRow
  issuePlace = maybe 0 fst <$> issue

  hiddenOut = memoryOf d512 (truncateB <$> issuePlace) hiddenWrite
  wideOut = memoryOf (SNat @1536) ((+) <$> base <*> issuePlace) wideWrite

  -- A simple dual-port memory with a register after it.
  memoryOf :: forall n b. (KnownNat b, 1 <= n)
         => SNat n -> Signal dom (Unsigned b) -> Signal dom (Maybe (Unsigned b, Values)) -> Signal dom Values
  memoryOf n at' w = pipe (errorX "not read") (blockRamU NoClearOnReset n (const (errorX "not written")) at' w)

  groups = (\i s from direct' gate h w c k one -> case i of
      Nothing -> Nothing
      Just (_, l) -> Just (V.Group (operationOf s gate one) (if from == FromHidden then h else w)
                                   (if direct' then k else case s of { Normalisation _ -> c; Rotation -> c; _ -> repeat 0 }) l))
    <$> foldl (\s _ -> register Nothing s) issue (replicate d2 ()) <*> stepOf <*> source <*> multiplying <*> gating
    <*> hiddenOut <*> wideOut <*> constant <*> delayLine d2 (repeat 0) four <*> oneHead
  operationOf s gate one = case s of
    Measurement | one -> V.Measurement V.Elements128
              | modelSize shape == 256 -> V.Measurement V.Elements256
              | modelSize shape == 512 -> V.Measurement V.Elements512
              | otherwise -> V.Measurement V.Elements2048
    Normalisation _ -> V.Normalisation
    Rotation -> V.Rotation
    Transfer -> if gate then V.Activation else V.Addition
  (vectorReady, vectorOut) = V.vectorUnit groups

  outPlace = register 0 ((\o n -> case o of { Just (_, True) -> 0; Just _ -> n + 1; _ -> n }) <$> vectorOut <*> outPlace) :: Signal dom WidePlace
  hiddenWrite = pipe Nothing ((\e t o n -> if isJust e then e else case o of { Just (v, _) | t == ToHidden -> Just (truncateB n, v); _ -> Nothing })
                              <$> embeddingWrite <*> target <*> vectorOut <*> outPlace)
  wideWrite = pipe Nothing ((\a t o n b c k v -> case (a, o, k) of
      (Just w, _, _) -> Just w
      (_, Just (x, _), _) | t == ToWide -> Just (b + n, x)
      (_, _, Just i) | c -> Just (i, v)
      _ -> Nothing) <$> attentionWrite <*> target <*> vectorOut <*> outPlace <*> base <*> collecting <*> collected <*> four)
  vectorWritten = (\t o -> (t == ToHidden || t == ToWide) && maybe False snd o) <$> target <*> vectorOut

  -- A measurement is complete when the unit is ready again. It stops being ready one cycle after the first group.
  measuring = register False ((\i s d old -> case i of
      Just (_, True) | s == Measurement -> True
      _ -> old && not d) <$> issue <*> stepOf <*> measured <*> measuring)
  measured = (\a b r -> a && b && r) <$> measuring <*> flagDelay d5 measuring <*> vectorReady

  -- ---------------------------------------------------------------------------------------------------------
  -- INT8 converter, and writing K and V to DRAM

  toInt8 = (\t -> t == ToActivations || t == ToQuery || t == ToKey || t == ToValue) <$> target
  toDram = pipe False ((\t -> t == ToKey || t == ToValue) <$> target)
  (_, small, converted) = quantiser toDram (mux toInt8 vectorOut (pure Nothing))

  -- 64 elements at a time.
  sixteen = pipe (repeat 0) ((\s old -> maybe old (\(_, v) -> old <<+ pack (reverse v)) s) <$> small <*> sixteen) :: Signal dom (Vec 16 (BitVector 32))
  packedAt = register Nothing ((\case
    Just (i, _)
      | (fromIntegral i :: Unsigned 11) .&. 15 == 15
      -> Just (truncateB ((fromIntegral i :: Unsigned 11) `shiftR` 4))
    _ -> Nothing) <$> small) :: Signal dom (Maybe (Unsigned 7))
  packed = (\i v -> (, pack (reverse v)) <$> i) <$> packedAt <*> sixteen

  -- The scale waits until the last elements are in.
  saved = register Nothing (cacheWrite <$> toDram <*> target <*> packed <*> delayLine d2 Nothing converted <*> block <*> request)
  cacheWrite False _ _ _ _ _ = Nothing
  cacheWrite _ t (Just (n, v)) _ b r =
    Just (Write (number (if t == ToKey then keysAt else valuesAt) + unpack (0 ++# pack b ++# pack (position r) ++# (truncateB (pack n) :: BitVector 1))) maxBound v)
  cacheWrite _ t _ (Just (Scale m e)) b r =
    Just (Write (number (if t == ToKey then keyScalesAt else valueScalesAt) + unpack (0 ++# pack b ++# slice d12 d5 (position r)))
                (3 `shiftL` (2 * fromIntegral (truncateB (position r) :: Unsigned 5)))
                (pack (repeat ((truncateB (pack e) :: BitVector 5) ++# (truncateB (pack m) :: BitVector 11)) :: Vec 32 (BitVector 16))))
  cacheWrite _ _ _ _ _ _ = Nothing

  -- At most 3 writes wait, because the next head starts when all have been accepted.
  queueIn, queueOut :: Signal dom (Unsigned 2)
  queueIn = register 0 ((\s n -> if isJust s then n + 1 else n) <$> saved <*> queueIn)
  queueOut = register 0 ((\w a n -> if isJust w && a then n + 1 else n) <$> writes <*> writeAccepted memory <*> queueOut)
  queued = asyncRam d4 queueOut ((\s n -> (,) n <$> s) <$> saved <*> queueIn)
  writes = (\i o w -> if i == o then Nothing else Just w) <$> queueIn <*> queueOut <*> queued
  queueEmpty = (==) <$> queueIn <*> queueOut

  storing = register False ((\c d old -> c || (old && not d)) <$> flagDelay d4 (isJust <$> converted) <*> stored <*> storing)
  stored = (&&) <$> storing <*> queueEmpty
  flushed = (\f r e w -> f && r && e && w) <$> instructionFlag (== Flush) <*> running <*> queueEmpty <*> written memory

-- | Split into elements, element 0 from the lowest bits.
unpackLow :: forall n b. (KnownNat n, KnownNat b) => BitVector (n * b) -> Vec n (BitVector b)
unpackLow = reverse . unpack

-- | Qwen3-1.7B. The candidates can be read one by one when it is not busy.
{-# ANN transformerTop
  (Synthesize
    { t_name   = "transformer"
    , t_inputs =
        [ PortName "clk", PortName "rst", PortName "en"
        , PortName "start", PortName "candidate_place"
        , PortName "burst_accepted", PortName "incoming", PortName "write_accepted", PortName "written"
        ]
    , t_output = PortProduct ""
        [ PortName "busy", PortName "candidate", PortName "burst", PortName "taken", PortName "write" ]
    }) #-}
{-# OPAQUE transformerTop #-}
transformerTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Start)
  -> Signal System (Index 20)
  -> Signal System Bool -> Signal System (Maybe Beat) -> Signal System Bool -> Signal System Bool
  -> ( Signal System Bool, Signal System (Maybe Candidate)
     , Signal System (Maybe Burst), Signal System Bool, Signal System (Maybe Write) )
transformerTop = exposeClockResetEnable $ \start place' a b c d ->
  let (busy, best, Requests{..}) = transformer qwen3 start (Memory a b c d)
  in (busy, register Nothing ((!!) <$> best <*> place'), burst, taken, writeRequest)
