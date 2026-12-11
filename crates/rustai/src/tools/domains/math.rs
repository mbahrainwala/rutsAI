//! `calculate` and `batch_calculate`: exact arithmetic so the model never does math in its head.

use anyhow::{Result, bail};

use super::expr::{Angle, Expr};
use crate::tools::{Access, Args, Ctx, Tool, Ty, fmt_num, req};

pub fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "calculate",
            group: "math",
            description: "Evaluate a math expression exactly. Use for ANY arithmetic instead of computing in your head. \
                          Operators + - * / % ^ ! and parentheses; functions sqrt cbrt pow abs round floor ceil \
                          sin cos tan asin acos atan (DEGREES) sinh cosh tanh ln log(base 10) log2 logn(b,x) exp \
                          factorial min max gcd lcm nCr nPr; constants pi e, ans = previous result.",
            keywords: "math arithmetic compute calculation sum add plus minus subtract multiply times product divide \
                       quotient percent percentage power square root exponent evaluate expression total average",
            params: vec![req(
                "expression",
                Ty::Str,
                "The expression, e.g. '2 + 3 * 4', 'sqrt(144)', '15% * 80' → write as '0.15 * 80'",
            )],
            access: Access::Pure,
            run: calculate,
        },
        Tool {
            name: "batch_calculate",
            group: "math",
            description: "Evaluate several expressions in one call (separated by ';' or newlines). Each may use \
                          `ans` for the previous line's result. Same syntax as calculate.",
            keywords: "math several multiple calculations batch list expressions compute",
            params: vec![req(
                "expressions",
                Ty::Str,
                "Expressions separated by ';' or newlines, e.g. '2^10; sqrt(144); ans + 1'",
            )],
            access: Access::Pure,
            run: batch,
        },
    ]
}

fn eval(ctx: &Ctx, expr: &str) -> Result<f64> {
    let ans = *ctx.last_result.lock().unwrap_or_else(|e| e.into_inner());
    let v = Expr::parse(expr, Angle::Degrees)?.eval(Some(ans))?;
    *ctx.last_result.lock().unwrap_or_else(|e| e.into_inner()) = v;
    Ok(v)
}

fn calculate(ctx: &Ctx, a: &Args) -> Result<String> {
    let expr = a.str("expression")?;
    match eval(ctx, &expr) {
        Ok(v) => Ok(format!(
            "Expression: {}\nResult: {}",
            expr.trim(),
            fmt_num(v)
        )),
        Err(e) => bail!("evaluating '{}': {e}", expr.trim()),
    }
}

fn batch(ctx: &Ctx, a: &Args) -> Result<String> {
    let exprs = a.str("expressions")?;
    let mut out = Vec::new();
    for (i, line) in exprs
        .split([';', '\n'])
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .enumerate()
    {
        let r = match eval(ctx, line) {
            Ok(v) => fmt_num(v),
            Err(e) => format!("Error: {e}"),
        };
        out.push(format!("{}. {line} = {r}", i + 1));
    }
    if out.is_empty() {
        bail!("no expressions given");
    }
    Ok(out.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn calc_and_batch() {
        let ctx = Ctx::test();
        let r = calculate(&ctx, &Args::of(json!({"expression": "2 + 3 * 4"}))).unwrap();
        assert!(r.ends_with("Result: 14"), "{r}");
        let r = batch(
            &ctx,
            &Args::of(json!({"expressions": "2^10; sqrt(144); ans + 1; 1/0x"})),
        )
        .unwrap();
        assert!(
            r.contains("1. 2^10 = 1024")
                && r.contains("3. ans + 1 = 13")
                && r.contains("4. 1/0x = Error"),
            "{r}"
        );
    }
}
