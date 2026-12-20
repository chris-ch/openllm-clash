-- | The steps of the whole model, for one pass of up to four positions.
module OpenLLM.Transformer.Program
  ( Instruction(..), Constants(..), Step(..), Source(..), Target(..), Span(..), program
  , headNormsPlace, rotaryPlace
  ) where

import Clash.Prelude
import OpenLLM.Transformer.Layout (Matrix(..))

-- | What a load puts into the memory for constants.
data Constants = HeaderConstants | FinalNormConstants | AttentionNormConstants | FeedNormConstants | HeadNormConstants | RotaryConstants
  deriving (Generic, NFDataX, Show, Eq)

data Step
  = Measurement
  | Normalisation (Unsigned 10)  -- ^ place of the weights in the memory for constants
  | Rotation
  | Transfer
  deriving (Generic, NFDataX, Show, Eq)

data Source = FromHidden | FromWide
  deriving (Generic, NFDataX, Show, Eq)

-- | The last four convert to INT8.
data Target = Nowhere | ToHidden | ToWide | ToActivations | ToQuery | ToKey | ToValue
  deriving (Generic, NFDataX, Show, Eq)

-- | The number of elements: 128, the model dimension or the FFN dimension.
data Span = OneHead | WholeModel | WholeFeed
  deriving (Generic, NFDataX, Show, Eq)

data Instruction
  = Load Constants
  | Elementwise Step Source Target Span  -- ^ for one position
  | EmbeddingLookup             -- ^ put the row of the token of one position into its hidden state
  | MatrixProduct Matrix        -- ^ INT8 activations of all positions times a matrix; see "OpenLLM.Transformer.Transformer" for where results go
  | Flush                       -- ^ wait until K and V are in DRAM
  | HeadAttention               -- ^ one KV head and its two query heads, for two positions; results go to the wide memory
  | EachPosition (Unsigned 6)   -- ^ go back to this instruction for the next position, until the last one
  | EachRound (Unsigned 6)      -- ^ the same, two positions at a time
  | EachQueryHead (Unsigned 6)  -- ^ go back to this instruction for the next head, until the last one
  | EachKVHead (Unsigned 6)
  | EachLayer (Unsigned 6)
  | OptionalEnd                 -- ^ end here if nobody needs the next token, as for most of a prompt
  | ProgramEnd
  deriving (Generic, NFDataX, Show, Eq)

-- | Places in the memory for constants, in groups of 4. The weights of a model norm are at 0.
headNormsPlace, rotaryPlace :: Unsigned 10
headNormsPlace = 512
rotaryPlace = 576

program :: Vec 64 Instruction
program = opening ++ attention ++ feedForward ++ closing ++ repeat ProgramEnd
 where
  opening
    =  Load HeaderConstants
    :> EmbeddingLookup                                                           -- 1
    :> EachPosition 1
    :> Nil
  attention
    =  Load AttentionNormConstants                                               -- 3
    :> Load HeadNormConstants
    :> Load RotaryConstants
    :> Elementwise Measurement FromHidden Nowhere WholeModel                     -- 6
    :> Elementwise (Normalisation 0) FromHidden ToActivations WholeModel
    :> EachPosition 6
    :> MatrixProduct Query
    :> Elementwise Measurement FromWide Nowhere OneHead                          -- 10
    :> Elementwise (Normalisation headNormsPlace) FromWide ToWide OneHead
    :> Elementwise Rotation FromWide ToQuery OneHead
    :> EachPosition 10
    :> EachQueryHead 10
    :> MatrixProduct Key
    :> Elementwise Measurement FromWide Nowhere OneHead                          -- 16
    :> Elementwise (Normalisation (headNormsPlace + 32)) FromWide ToWide OneHead
    :> Elementwise Rotation FromWide ToKey OneHead
    :> EachPosition 16
    :> EachKVHead 16
    :> MatrixProduct Value
    :> Elementwise Transfer FromWide ToValue OneHead                             -- 22
    :> EachPosition 22
    :> EachKVHead 22
    :> Flush
    :> HeadAttention                                                             -- 26
    :> EachRound 26
    :> EachKVHead 26
    :> Elementwise Transfer FromWide ToActivations WholeModel                    -- 29
    :> EachPosition 29
    :> MatrixProduct Output
    :> Nil
  feedForward
    =  Load FeedNormConstants
    :> Elementwise Measurement FromHidden Nowhere WholeModel                     -- 33
    :> Elementwise (Normalisation 0) FromHidden ToActivations WholeModel
    :> EachPosition 33
    :> MatrixProduct Gate
    :> MatrixProduct Up
    :> Elementwise Transfer FromWide ToActivations WholeFeed                     -- 38
    :> EachPosition 38
    :> MatrixProduct Down
    :> EachLayer 3
    :> Nil
  closing
    =  OptionalEnd
    :> Load FinalNormConstants
    :> Elementwise Measurement FromHidden Nowhere WholeModel                     -- 44
    :> Elementwise (Normalisation 0) FromHidden ToActivations WholeModel
    :> EachPosition 44
    :> MatrixProduct Embedding
    :> Nil
