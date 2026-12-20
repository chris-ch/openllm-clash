-- | Where everything is in DRAM (doc/qwen3-sizes.md, sections 4 and 5). All addresses count beats of 64 bytes.
module OpenLLM.Transformer.Layout
  ( Shape(..), qwen3, layerCount, contextLength, modelSize, feedSize
  , Address, Matrix(..), Part(..), layerMatrices, rows, columns, scaleBeats, dataBeats, matrixBeats
  , offset, layerStride, normBeats
  , headerAt, embeddingAt, finalNormAt, rotaryAt, layersAt, keysAt, valuesAt, keyScalesAt, valueScalesAt, imageEnd
  ) where

import Clash.Prelude

-- | Everything else follows: two query heads of 128 elements per KV head, and an FFN three times as wide as
-- the model. Memories always have the full size, so this only changes where the counters stop.
data Shape = Shape
  { kvHeads    :: Int
  , vocabulary :: Int
  }

qwen3 :: Shape
qwen3 = Shape 8 151936

-- | Of Qwen3-1.7B. The hardware is told the number of layers for each token.
layerCount, contextLength :: Int
layerCount = 28
contextLength = 8192

modelSize, feedSize :: Shape -> Int
modelSize s = 256 * kvHeads s
feedSize s = 3 * modelSize s

type Address = Unsigned 26

-- | The matrices of a layer in the order of their exponents in DRAM, then the one that all layers share.
data Matrix = Query | Key | Value | Output | Gate | Down | Up | Embedding
  deriving (Generic, NFDataX, Show, Eq, Enum, Bounded)

data Part
  = AttentionNorm
  | HeadNorms        -- ^ weights for Q, then K, then one beat with the exponents of the 7 matrices
  | FeedNorm
  | Weights Matrix
  deriving (Generic, NFDataX, Show, Eq)

layerMatrices :: [Matrix]
layerMatrices = [Query, Key, Value, Output, Gate, Down, Up]

rows, columns, scaleBeats, dataBeats, matrixBeats :: Shape -> Matrix -> Int
rows s m = case m of
  Query  -> modelSize s
  Key    -> modelSize s `div` 2
  Value  -> modelSize s `div` 2
  Output -> modelSize s
  Gate   -> feedSize s
  Down   -> modelSize s
  Up     -> feedSize s
  Embedding -> vocabulary s
columns s m = if m == Down then feedSize s else modelSize s
scaleBeats s m = (columns s m + 2047) `div` 2048
dataBeats s m = columns s m `div` 128
matrixBeats s m = rows s m * (scaleBeats s m + dataBeats s m)

-- | Weights of a norm over the model dimension: 16 per beat.
normBeats :: Shape -> Int
normBeats s = modelSize s `div` 16

-- | Start of each part within a layer. Every part is aligned to 4 KiB. Written without lists, so that Clash can
-- turn it into constants.
offset :: Shape -> Part -> Int
offset s part = case part of
  AttentionNorm  -> 0
  Weights Query  -> query
  Weights Key    -> key
  Weights Value  -> value
  HeadNorms      -> heads
  Weights Output -> output
  FeedNorm       -> feed
  Weights Gate   -> gate
  Weights Down   -> down
  Weights Up     -> up
  Weights Embedding -> 0  -- not in a layer
 where
  query  = aligned (normBeats s)
  key    = query + aligned (matrixBeats s Query)
  value  = key + aligned (matrixBeats s Key)
  heads  = value + aligned (matrixBeats s Value)
  output = heads + 64
  feed   = output + aligned (matrixBeats s Output)
  gate   = feed + aligned (normBeats s)
  down   = gate + aligned (matrixBeats s Gate)
  up     = down + aligned (matrixBeats s Down)

aligned :: Int -> Int
aligned n = (n + 63) `div` 64 * 64

layerStride :: Shape -> Int
layerStride s = offset s (Weights Up) + aligned (matrixBeats s Up)

headerAt, embeddingAt, finalNormAt, rotaryAt, layersAt, keysAt, valuesAt, keyScalesAt, valueScalesAt, imageEnd :: Int
headerAt      = 0  -- its first byte is the exponent of the embedding
embeddingAt   = 0x00001000 `div` 64
finalNormAt   = 0x09DA7000 `div` 64
rotaryAt      = 0x09DA9000 `div` 64
layersAt      = 0x09FA9000 `div` 64
keysAt        = 0x36A35000 `div` 64
valuesAt      = 0x44A35000 `div` 64
keyScalesAt   = 0x52A35000 `div` 64
valueScalesAt = 0x52DB5000 `div` 64
imageEnd      = 0x53135000 `div` 64
