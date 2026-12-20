-- | Reads the test vectors written by python/vectors.py.
module OpenLLM.Vectors (Case, field, single, testVector, testVectors) where

import qualified Data.List as L
import Data.Maybe (fromMaybe)
import Prelude

type Case = [(String, [Integer])]

testVectors :: String -> IO [Case]
testVectors step = do
  text <- readFile ("test/vectors/" ++ step ++ ".txt")
  pure (map (map parsedLine) (blocks (lines text)))
 where
  parsedLine line = let (name, rest) = break (== ':') line in (name, map read (words (drop 1 rest)))
  blocks ls = case dropWhile null ls of
    [] -> []
    ls' -> let (block, rest) = L.break null ls' in block : blocks rest

-- | For files with exactly one case.
testVector :: String -> IO Case
testVector step = do
  cases <- testVectors step
  case cases of
    [c] -> pure c
    _ -> error (step ++ " does not have exactly one case")

field :: String -> Case -> [Integer]
field name = fromMaybe (error ("no field " ++ name)) . lookup name

single :: String -> Case -> Integer
single name c = case field name c of
  [x] -> x
  _ -> error (name ++ " is not a single value")
