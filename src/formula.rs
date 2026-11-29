use std::{collections::HashSet, error::Error, io::Read};

use serde::{Deserialize, Serialize};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const VERSION: u32 = 1;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Term {
    Intercept,
    Input { index: usize },
    Product { left: usize, right: usize },
}

impl Term {
    pub fn evaluate(self, inputs: &[f64]) -> f64 {
        match self {
            Self::Intercept => 1.0,
            Self::Input { index } => inputs[index],
            Self::Product { left, right } => inputs[left] * inputs[right],
        }
    }

    fn label(self, inputs: &[String]) -> String {
        match self {
            Self::Intercept => String::new(),
            Self::Input { index } => format!(" * {}", inputs[index]),
            Self::Product { left, right } => format!(" * {} * {}", inputs[left], inputs[right]),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FormulaSpec {
    inputs: Vec<String>,
    outputs: Vec<String>,
    terms: Vec<Term>,
}

impl FormulaSpec {
    pub fn linear(inputs: Vec<String>, outputs: Vec<String>) -> Result<Self> {
        let terms = std::iter::once(Term::Intercept)
            .chain((0..inputs.len()).map(|index| Term::Input { index }))
            .collect();
        let spec = Self {
            inputs,
            outputs,
            terms,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn add_product(&mut self, product: &str) -> Result<()> {
        let (left, right) = product.split_once('*').ok_or_else(|| {
            format!("expected a product in the form INPUT*INPUT, got {product:?}")
        })?;
        let index = |name: &str| {
            self.inputs
                .iter()
                .position(|input| input == name.trim())
                .ok_or_else(|| format!("unknown input {name:?} in product {product:?}"))
        };
        let (left, right) = (index(left)?, index(right)?);
        let term = Term::Product {
            left: left.min(right),
            right: left.max(right),
        };
        if self.terms.contains(&term) {
            return Err(format!("product {product:?} is already in the formula").into());
        }
        self.terms.push(term);
        Ok(())
    }

    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }

    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub fn product_candidates(&self) -> impl Iterator<Item = (Term, String)> + '_ {
        (0..self.inputs.len()).flat_map(move |left| {
            (left..self.inputs.len()).filter_map(move |right| {
                let term = Term::Product { left, right };
                let names = [&self.inputs[left], &self.inputs[right]];
                if self.terms.contains(&term)
                    || names
                        .iter()
                        .any(|name| name.contains('*') || name.trim() != *name)
                {
                    return None;
                }
                Some((term, format!("{}*{}", names[0], names[1])))
            })
        })
    }

    pub fn labeled_columns(&self) -> Vec<String> {
        self.inputs.iter().chain(&self.outputs).cloned().collect()
    }

    fn validate(&self) -> Result<()> {
        if self.inputs.is_empty() || self.outputs.is_empty() || self.terms.is_empty() {
            return Err("formula requires inputs, outputs, and terms".into());
        }
        let mut names = HashSet::new();
        for name in self.inputs.iter().chain(&self.outputs) {
            if name.trim().is_empty() || !names.insert(name) {
                return Err(format!("empty or repeated formula column {name:?}").into());
            }
        }
        let mut seen = HashSet::new();
        for (index, &term) in self.terms.iter().enumerate() {
            let valid = match term {
                Term::Intercept => true,
                Term::Input { index } => index < self.inputs.len(),
                Term::Product { left, right } => left <= right && right < self.inputs.len(),
            };
            if !valid || !seen.insert(term) {
                return Err(format!("invalid or repeated formula term at index {index}").into());
            }
        }
        Ok(())
    }

    pub fn expand(&self, inputs: &[f64]) -> Result<Vec<f64>> {
        if inputs.len() != self.inputs.len() {
            return Err(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )
            .into());
        }
        self.terms
            .iter()
            .enumerate()
            .map(|(index, term)| {
                let value = term.evaluate(inputs);
                if !value.is_finite() {
                    return Err(
                        format!("non-finite value for formula term at index {index}").into(),
                    );
                }
                Ok(value)
            })
            .collect()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Formula {
    version: u32,
    spec: FormulaSpec,
    coefficients: Vec<Vec<f64>>,
}

impl Formula {
    pub fn new(spec: FormulaSpec, coefficients: Vec<Vec<f64>>) -> Result<Self> {
        let formula = Self {
            version: VERSION,
            spec,
            coefficients,
        };
        formula.validate()?;
        Ok(formula)
    }

    pub fn from_json(reader: impl Read) -> Result<Self> {
        let formula: Self = serde_json::from_reader(reader)?;
        formula.validate()?;
        Ok(formula)
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn spec(&self) -> &FormulaSpec {
        &self.spec
    }

    fn validate(&self) -> Result<()> {
        if self.version != VERSION {
            return Err(format!("unsupported formula version {}", self.version).into());
        }
        self.spec.validate()?;
        if self.coefficients.len() != self.spec.outputs.len() {
            return Err("coefficient matrix must have one row per output".into());
        }
        for (name, coefficients) in self.spec.outputs.iter().zip(&self.coefficients) {
            if coefficients.len() != self.spec.term_count()
                || coefficients.iter().any(|value| !value.is_finite())
            {
                return Err(
                    format!("output {name:?} requires one finite coefficient per term").into(),
                );
            }
        }
        Ok(())
    }

    pub fn predict(&self, inputs: &[f64]) -> Result<Vec<f64>> {
        let terms = self.spec.expand(inputs)?;
        self.spec
            .outputs
            .iter()
            .zip(&self.coefficients)
            .map(|(name, coefficients)| {
                let prediction: f64 = terms
                    .iter()
                    .zip(coefficients)
                    .map(|(term, coefficient)| term * coefficient)
                    .sum();
                if !prediction.is_finite() {
                    return Err(format!("non-finite prediction for output {name:?}").into());
                }
                Ok(prediction)
            })
            .collect()
    }

    pub fn equations(&self) -> impl Iterator<Item = String> + '_ {
        self.spec
            .outputs
            .iter()
            .zip(&self.coefficients)
            .map(|(name, coefficients)| {
                let mut equation = format!("{name} =");
                for (index, (&coefficient, &term)) in
                    coefficients.iter().zip(&self.spec.terms).enumerate()
                {
                    let sign = if coefficient.is_sign_negative() {
                        " - "
                    } else if index == 0 {
                        " "
                    } else {
                        " + "
                    };
                    equation.push_str(&format!(
                        "{sign}{}{label}",
                        coefficient.abs(),
                        label = term.label(&self.spec.inputs)
                    ));
                }
                equation
            })
    }
}
