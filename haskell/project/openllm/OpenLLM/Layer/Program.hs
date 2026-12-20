-- | The steps of one layer, for one token.
module OpenLLM.Layer.Program
  ( Instruction(..), Constants(..), Step(..), Source(..), Target(..), Span(..), program
  , headNormsPlace, rotaryPlace
  ) where

import Clash.Prelude
import OpenLLM.Layer.Layout (Matrix(..))

-- | What a load puts into the memory for constants.
data Constants = LoadAttentionNorm | LoadFeedNorm | LoadHeadNorms | LoadRotary
  deriving (Generic, NFDataX, Show, Eq)

data Step
  = Measuring
  | Normalising (Unsigned 10)  -- ^ place of the weights in the memory for constants
  | Rotating
  | Passing
  deriving (Generic, NFDataX, Show, Eq)

data Source = FromHidden | FromWide
  deriving (Generic, NFDataX, Show, Eq)

-- | The last four convert to INT8.
data Target = Nowhere | ToHidden | ToWide | ToActivations | ToQuery | ToKey | ToValue
  deriving (Generic, NFDataX, Show, Eq)

data Span = OneHead | WholeModel
  deriving (Generic, NFDataX, Show, Eq)

data Instruction
  = Load Constants
  | Elementwise Step Source Target Span
  | Multiply Matrix        -- ^ INT8 activations times a matrix; see 'OpenLLM.Layer.Layer' for where results go
  | Flush                  -- ^ wait until K and V are in DRAM
  | Attend                 -- ^ one KV head and its two query heads; results go to the wide memory
  | EachQueryHead (Unsigned 5)  -- ^ go back to this instruction for the next head, until the last one
  | EachKVHead (Unsigned 5)
  | Finish
  deriving (Generic, NFDataX, Show, Eq)

-- | Places in the memory for constants, in groups of 4. The weights of a model norm are at 0.
headNormsPlace, rotaryPlace :: Unsigned 10
headNormsPlace = 512
rotaryPlace = 576

program :: Vec 32 Instruction
program = attention ++ feedForward ++ repeat Finish
 where
  attention
    =  Load LoadAttentionNorm
    :> Load LoadHeadNorms
    :> Load LoadRotary
    :> Elementwise Measuring FromHidden Nowhere WholeModel
    :> Elementwise (Normalising 0) FromHidden ToActivations WholeModel
    :> Multiply Query
    :> Elementwise Measuring FromWide Nowhere OneHead                            -- 6
    :> Elementwise (Normalising headNormsPlace) FromWide ToWide OneHead
    :> Elementwise Rotating FromWide ToQuery OneHead
    :> EachQueryHead 6
    :> Multiply Key
    :> Elementwise Measuring FromWide Nowhere OneHead                            -- 11
    :> Elementwise (Normalising (headNormsPlace + 32)) FromWide ToWide OneHead
    :> Elementwise Rotating FromWide ToKey OneHead
    :> EachKVHead 11
    :> Multiply Value
    :> Elementwise Passing FromWide ToValue OneHead                              -- 16
    :> EachKVHead 16
    :> Flush
    :> Attend                                                                    -- 19
    :> EachKVHead 19
    :> Elementwise Passing FromWide ToActivations WholeModel
    :> Multiply Output
    :> Nil
  feedForward
    =  Load LoadFeedNorm
    :> Elementwise Measuring FromHidden Nowhere WholeModel
    :> Elementwise (Normalising 0) FromHidden ToActivations WholeModel
    :> Multiply Gate
    :> Multiply Up
    :> Multiply Down
    :> Nil
