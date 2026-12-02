//! Expression AST node formatting for `Dumper`.

#[allow(unused_imports)]
use super::*;

impl Dumper<'_> {
    pub(super) fn write_expr(&mut self, expr: &Expr) {
        let mut first = true;
        match expr {
            Expr::BoolOp(e) => {
                self.out.push_str("BoolOp(");
                self.sep(&mut first);
                self.out.push_str("op=");
                self.out.push_str(match e.op {
                    BoolOp::And => "And()",
                    BoolOp::Or => "Or()",
                });
                self.write_list("values", &e.values, &mut first, Self::write_expr);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::NamedExpr(e) => {
                self.out.push_str("NamedExpr(");
                self.sep(&mut first);
                self.out.push_str("target=");
                self.write_expr(&e.target);
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::BinOp(e) => {
                self.out.push_str("BinOp(");
                self.sep(&mut first);
                self.out.push_str("left=");
                self.write_expr(&e.left);
                self.sep(&mut first);
                self.out.push_str("op=");
                self.write_operator(e.op);
                self.sep(&mut first);
                self.out.push_str("right=");
                self.write_expr(&e.right);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::UnaryOp(e) => {
                self.out.push_str("UnaryOp(");
                self.sep(&mut first);
                self.out.push_str("op=");
                self.out.push_str(match e.op {
                    UnaryOp::Invert => "Invert()",
                    UnaryOp::Not => "Not()",
                    UnaryOp::UAdd => "UAdd()",
                    UnaryOp::USub => "USub()",
                });
                self.sep(&mut first);
                self.out.push_str("operand=");
                self.write_expr(&e.operand);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Lambda(e) => {
                self.out.push_str("Lambda(");
                self.sep(&mut first);
                self.out.push_str("args=");
                self.write_arguments(&e.args);
                self.sep(&mut first);
                self.out.push_str("body=");
                self.write_expr(&e.body);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::IfExp(e) => {
                self.out.push_str("IfExp(");
                self.sep(&mut first);
                self.out.push_str("test=");
                self.write_expr(&e.test);
                self.sep(&mut first);
                self.out.push_str("body=");
                self.write_expr(&e.body);
                self.sep(&mut first);
                self.out.push_str("orelse=");
                self.write_expr(&e.orelse);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Dict(e) => {
                self.out.push_str("Dict(");
                self.write_list("keys", &e.keys, &mut first, |d, k| match k {
                    Some(expr) => d.write_expr(expr),
                    None => d.out.push_str("None"),
                });
                self.write_list("values", &e.values, &mut first, Self::write_expr);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Set(e) => {
                self.out.push_str("Set(");
                self.write_list("elts", &e.elts, &mut first, Self::write_expr);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::ListComp(e) => {
                self.out.push_str("ListComp(");
                self.sep(&mut first);
                self.out.push_str("elt=");
                self.write_expr(&e.elt);
                self.write_list(
                    "generators",
                    &e.generators,
                    &mut first,
                    Self::write_comprehension,
                );
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::SetComp(e) => {
                self.out.push_str("SetComp(");
                self.sep(&mut first);
                self.out.push_str("elt=");
                self.write_expr(&e.elt);
                self.write_list(
                    "generators",
                    &e.generators,
                    &mut first,
                    Self::write_comprehension,
                );
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::DictComp(e) => {
                self.out.push_str("DictComp(");
                self.sep(&mut first);
                self.out.push_str("key=");
                self.write_expr(&e.key);
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.write_list(
                    "generators",
                    &e.generators,
                    &mut first,
                    Self::write_comprehension,
                );
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::GeneratorExp(e) => {
                self.out.push_str("GeneratorExp(");
                self.sep(&mut first);
                self.out.push_str("elt=");
                self.write_expr(&e.elt);
                self.write_list(
                    "generators",
                    &e.generators,
                    &mut first,
                    Self::write_comprehension,
                );
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Await(e) => {
                self.out.push_str("Await(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Yield(e) => {
                self.out.push_str("Yield(");
                if let Some(val) = &e.value {
                    self.sep(&mut first);
                    self.out.push_str("value=");
                    self.write_expr(val);
                }
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::YieldFrom(e) => {
                self.out.push_str("YieldFrom(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Compare(e) => {
                self.out.push_str("Compare(");
                self.sep(&mut first);
                self.out.push_str("left=");
                self.write_expr(&e.left);
                self.write_list("ops", &e.ops, &mut first, |d, &op| d.write_cmp_op(op));
                self.write_list("comparators", &e.comparators, &mut first, Self::write_expr);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Call(e) => {
                self.out.push_str("Call(");
                self.sep(&mut first);
                self.out.push_str("func=");
                self.write_expr(&e.func);
                self.write_list("args", &e.args, &mut first, Self::write_expr);
                self.write_list("keywords", &e.keywords, &mut first, Self::write_keyword);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::FormattedValue(e) => {
                self.out.push_str("FormattedValue(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.sep(&mut first);
                let _ = write!(self.out, "conversion={}", e.conversion.as_i8());
                if let Some(spec) = &e.format_spec {
                    self.sep(&mut first);
                    self.out.push_str("format_spec=");
                    self.write_expr(spec);
                }
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Interpolation(e) => {
                self.out.push_str("Interpolation(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.sep(&mut first);
                self.out.push_str("str=");
                self.out.push_str(&format_py_str_repr(&e.expr_str));
                self.sep(&mut first);
                let _ = write!(self.out, "conversion={}", e.conversion.as_i8());
                if let Some(spec) = &e.format_spec {
                    self.sep(&mut first);
                    self.out.push_str("format_spec=");
                    self.write_expr(spec);
                }
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::JoinedStr(e) => {
                self.out.push_str("JoinedStr(");
                self.write_list("values", &e.values, &mut first, Self::write_expr);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::TemplateStr(e) => {
                self.out.push_str("TemplateStr(");
                self.write_list("values", &e.values, &mut first, Self::write_expr);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::BoolLiteral(e) => {
                self.out.push_str("Constant(");
                self.sep(&mut first);
                self.out
                    .push_str(if e.value { "value=True" } else { "value=False" });
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::NoneLiteral(r) => {
                self.out.push_str("Constant(");
                self.sep(&mut first);
                self.out.push_str("value=None");
                self.write_attrs(*r, &mut first);
                self.out.push(')');
            }
            Expr::EllipsisLiteral(r) => {
                self.out.push_str("Constant(");
                self.sep(&mut first);
                self.out.push_str("value=Ellipsis");
                self.write_attrs(*r, &mut first);
                self.out.push(')');
            }
            Expr::IntLiteral(e) => {
                self.out.push_str("Constant(");
                self.sep(&mut first);
                let _ = write!(self.out, "value={}", e.value);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::FloatLiteral(e) => {
                self.out.push_str("Constant(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.out.push_str(&format_py_float_repr(e.value));
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::ComplexLiteral(e) => {
                self.out.push_str("Constant(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.out.push_str(&format_py_complex_repr(e.imag));
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::StringLiteral(e) => {
                self.out.push_str("Constant(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.out.push_str(&format_py_str_repr(&e.value));
                if e.kind == StringKind::Unicode {
                    self.sep(&mut first);
                    self.out.push_str("kind='u'");
                }
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::BytesLiteral(e) => {
                self.out.push_str("Constant(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.out.push_str(&format_py_bytes_repr(&e.value));
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Attribute(e) => {
                self.out.push_str("Attribute(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.sep(&mut first);
                self.out.push_str("attr=");
                self.write_sym(e.attr);
                self.sep(&mut first);
                self.out.push_str("ctx=");
                self.write_ctx(e.ctx);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Subscript(e) => {
                self.out.push_str("Subscript(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.sep(&mut first);
                self.out.push_str("slice=");
                self.write_expr(&e.slice);
                self.sep(&mut first);
                self.out.push_str("ctx=");
                self.write_ctx(e.ctx);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Starred(e) => {
                self.out.push_str("Starred(");
                self.sep(&mut first);
                self.out.push_str("value=");
                self.write_expr(&e.value);
                self.sep(&mut first);
                self.out.push_str("ctx=");
                self.write_ctx(e.ctx);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Name(e) => {
                self.out.push_str("Name(");
                self.sep(&mut first);
                self.out.push_str("id=");
                self.write_sym(e.id);
                self.sep(&mut first);
                self.out.push_str("ctx=");
                self.write_ctx(e.ctx);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::List(e) => {
                self.out.push_str("List(");
                self.write_list("elts", &e.elts, &mut first, Self::write_expr);
                self.sep(&mut first);
                self.out.push_str("ctx=");
                self.write_ctx(e.ctx);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Tuple(e) => {
                self.out.push_str("Tuple(");
                self.write_list("elts", &e.elts, &mut first, Self::write_expr);
                self.sep(&mut first);
                self.out.push_str("ctx=");
                self.write_ctx(e.ctx);
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Slice(e) => {
                self.out.push_str("Slice(");
                if let Some(l) = &e.lower {
                    self.sep(&mut first);
                    self.out.push_str("lower=");
                    self.write_expr(l);
                }
                if let Some(u) = &e.upper {
                    self.sep(&mut first);
                    self.out.push_str("upper=");
                    self.write_expr(u);
                }
                if let Some(s) = &e.step {
                    self.sep(&mut first);
                    self.out.push_str("step=");
                    self.write_expr(s);
                }
                self.write_attrs(e.range, &mut first);
                self.out.push(')');
            }
            Expr::Error(r) => {
                self.out.push_str("Error(");
                self.write_attrs(*r, &mut first);
                self.out.push(')');
            }
        }
    }
}
