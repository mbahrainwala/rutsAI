//! Tool implementations, one module per domain (ported from the Java MCP server's tool classes).

pub mod expr;
pub mod util;

mod aero;
mod ai;
mod astronomy;
mod biology;
mod calculus;
mod chemistry;
mod datetime;
mod encoding;
mod finance;
mod generate;
mod color;
mod data;
mod text;
mod network;
mod office;
mod geometry;
mod health;
mod math;
mod units;
mod physics;
mod probability;

use super::Tool;

pub fn all() -> Vec<Tool> {
    let mut v = Vec::new();
    v.extend(math::tools());
    v.extend(calculus::tools());
    v.extend(geometry::tools());
    v.extend(physics::tools());
    v.extend(chemistry::tools());
    v.extend(biology::tools());
    v.extend(astronomy::tools());
    v.extend(aero::tools());
    v.extend(probability::tools());
    v.extend(finance::tools());
    v.extend(health::tools());
    v.extend(datetime::tools());
    v.extend(units::tools());
    v.extend(encoding::tools());
    v.extend(color::tools());
    v.extend(network::tools());
    v.extend(data::tools());
    v.extend(text::tools());
    v.extend(ai::tools());
    v.extend(office::tools());
    v.extend(generate::tools());
    v
}
