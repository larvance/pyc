//! HPy 0.9 dynamic type/module creation (`HPyType_FromSpec`, `HPy_New`, `build_hpy_context`).

#[allow(unused_imports)]
use super::*;

pub(super) struct HpyTypeMeta {
    pub(super) name: String,
    pub(super) basicsize: usize,
    pub(super) methods: Vec<(String, usize, c_int)>,
    pub(super) members: Vec<(String, c_int, isize, c_int)>,
    pub(super) getsets: Vec<(String, usize, usize, usize)>,
    pub(super) tp_new: Option<usize>,
    pub(super) tp_init: Option<usize>,
    pub(super) tp_destroy: Option<usize>,
    pub(super) tp_repr: Option<usize>,
    pub(super) tp_str: Option<usize>,
    pub(super) tp_call: Option<usize>,
    pub(super) tp_richcompare: Option<usize>,
    pub(super) tp_hash: Option<usize>,
    pub(super) nb_add: Option<usize>,
    pub(super) nb_sub: Option<usize>,
    pub(super) nb_mul: Option<usize>,
    pub(super) nb_neg: Option<usize>,
    pub(super) sq_len: Option<usize>,
    pub(super) sq_item: Option<usize>,
    pub(super) mp_len: Option<usize>,
    pub(super) mp_sub: Option<usize>,
    pub(super) mp_ass_sub: Option<usize>,
}

pub(super) struct HpyInstPayload {
    pub(super) type_bits: u64,
    pub(super) data_ptr: usize,
    pub(super) destroy_fn: Option<usize>,
}

impl Drop for HpyInstPayload {
    fn drop(&mut self) {
        if self.data_ptr != 0 {
            if let Some(daddr) = self.destroy_fn {
                let dtor: HPyFuncDestroy = unsafe { std::mem::transmute(daddr) };
                unsafe { dtor(self.data_ptr as *mut c_void) };
            }
            unsafe { free(self.data_ptr as *mut c_void) };
            self.data_ptr = 0;
        }
    }
}

pub(super) fn invoke_hpy_method(
    ctx_addr: usize,
    self_h: HPy,
    impl_addr: usize,
    sig: c_int,
    args: &[PyVal],
    kw: &[(String, PyVal)],
) -> PyVal {
    let cptr = ctx_addr as *mut HPyContext;
    let res = match sig {
        HPY_FUNC_NOARGS => {
            let func: HPyFuncNoargs = unsafe { std::mem::transmute(impl_addr) };
            unsafe { func(cptr, self_h) }
        }
        HPY_FUNC_O => {
            let a = HPy::from_val(args.first().copied().unwrap_or(PyVal::NONE));
            let func: HPyFuncO = unsafe { std::mem::transmute(impl_addr) };
            unsafe { func(cptr, self_h, a) }
        }
        HPY_FUNC_VARARGS => {
            let hargs: Vec<HPy> = args.iter().map(|&v| HPy::from_val(v)).collect();
            let func: HPyFuncVarargs = unsafe { std::mem::transmute(impl_addr) };
            unsafe { func(cptr, self_h, hargs.as_ptr(), hargs.len()) }
        }
        HPY_FUNC_KEYWORDS => {
            let mut hargs: Vec<HPy> = args.iter().map(|&v| HPy::from_val(v)).collect();
            let mut knames = Vec::with_capacity(kw.len());
            for (k, v) in kw {
                knames.push(pyc_rt::heap::make_str(k.clone()));
                hargs.push(HPy::from_val(*v));
            }
            let kwtup = if knames.is_empty() {
                HPy::NULL
            } else {
                HPy::from_val(pyc_rt::heap::alloc(PycObj::Tuple(knames)))
            };
            let func: HPyFuncKeywords = unsafe { std::mem::transmute(impl_addr) };
            unsafe { func(cptr, self_h, hargs.as_ptr(), args.len(), kwtup) }
        }
        _ => HPy::NULL,
    };
    if res.i == 0 {
        PyVal::NONE
    } else {
        res.to_val()
    }
}

pub(super) fn build_hpy_args_kw(args: &[PyVal], kw: &[(String, PyVal)]) -> (Vec<HPy>, HPy) {
    let mut hargs: Vec<HPy> = args.iter().map(|&v| HPy::from_val(v)).collect();
    let mut knames = Vec::with_capacity(kw.len());
    for (k, v) in kw {
        knames.push(pyc_rt::heap::make_str(k.clone()));
        hargs.push(HPy::from_val(*v));
    }
    let kwtup = if knames.is_empty() {
        HPy::NULL
    } else {
        HPy::from_val(pyc_rt::heap::alloc(PycObj::Tuple(knames)))
    };
    (hargs, kwtup)
}

pub(super) fn extract_hpy_type_meta(h_type: HPy) -> Option<Arc<HpyTypeMeta>> {
    let id = h_type.to_val().as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj { payload, .. } => Arc::clone(&payload.0).downcast::<HpyTypeMeta>().ok(),
        _ => None,
    })
    .flatten()
}

pub(super) fn extract_hpy_inst_payload(v: PyVal) -> Option<Arc<HpyInstPayload>> {
    let id = v.as_obj()?;
    pyc_rt::arena::with_obj(id, |o| match o {
        PycObj::NativeObj { payload, .. } => {
            Arc::clone(&payload.0).downcast::<HpyInstPayload>().ok()
        }
        _ => None,
    })
    .flatten()
}

pub(super) fn alloc_hpy_instance(
    ctx: *mut HPyContext,
    h_type: HPy,
    meta: &Arc<HpyTypeMeta>,
) -> (HPy, *mut c_void) {
    let sz = meta.basicsize.max(8);
    let data = unsafe { calloc(1, sz) };
    let data_addr = data as usize;
    let ctx_addr = ctx as usize;
    let payload = Arc::new(HpyInstPayload {
        type_bits: h_type.i,
        data_ptr: data_addr,
        destroy_fn: meta.tp_destroy,
    });
    let inst_val = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: meta.name.clone(),
            attrs: Vec::new(),
            payload: NativePayload(payload),
        })
    });
    let self_h = HPy::from_val(inst_val);
    let mut attrs: Vec<(String, PyVal)> = Vec::new();

    for (mname, impl_addr, sig) in &meta.methods {
        let ia = *impl_addr;
        let sg = *sig;
        attrs.push((
            mname.clone(),
            make_fn(mname, move |args, kw| {
                invoke_hpy_method(ctx_addr, self_h, ia, sg, args, kw)
            }),
        ));
    }

    if !meta.members.is_empty() || !meta.getsets.is_empty() {
        let mems = meta.members.clone();
        let gss = meta.getsets.clone();
        let tname_ga = meta.name.clone();
        let mems2 = mems.clone();
        let gss2 = gss.clone();
        let tname_sa = meta.name.clone();
        attrs.push((
            "__getattr__".to_owned(),
            make_fn("__getattr__", move |args, _| {
                let attr = args.first().map_or_else(String::new, |&v| fmt::py_str(v));
                if let Some((_, kind, offset, _)) = mems.iter().find(|(n, ..)| n == &attr) {
                    if *kind == abi3_ext::T_OBJECT || *kind == abi3_ext::T_OBJECT_EX {
                        let bits =
                            unsafe { *((data_addr as *const u8).offset(*offset) as *const u64) };
                        return if bits == 0 {
                            if *kind == abi3_ext::T_OBJECT_EX {
                                pyc_rt::heap::raise_msg("AttributeError", "member not set")
                            } else {
                                PyVal::NONE
                            }
                        } else {
                            PyVal::from_bits(bits)
                        };
                    }
                    return unsafe {
                        abi3_ext::read_c_member(data_addr as *const u8, *kind, *offset)
                    };
                }
                if let Some((_, gaddr, _, clos)) = gss.iter().find(|(n, ..)| n == &attr) {
                    if *gaddr == 0 {
                        return pyc_rt::heap::raise_msg(
                            "AttributeError",
                            format!("unreadable attribute '{attr}'"),
                        );
                    }
                    let getter: HPyFuncGetter = unsafe { std::mem::transmute(*gaddr) };
                    let r = unsafe {
                        getter(ctx_addr as *mut HPyContext, self_h, *clos as *mut c_void)
                    };
                    return if r.i == 0 { PyVal::NONE } else { r.to_val() };
                }
                pyc_rt::heap::raise_msg(
                    "AttributeError",
                    format!("'{tname_ga}' object has no attribute '{attr}'"),
                )
            }),
        ));
        attrs.push((
            "__setattr__".to_owned(),
            make_fn("__setattr__", move |args, _| {
                if args.len() < 2 {
                    return PyVal::NONE;
                }
                let attr = fmt::py_str(args[0]);
                let val = args[1];
                if let Some((_, kind, offset, ro)) = mems2.iter().find(|(n, ..)| n == &attr) {
                    if *ro != 0 {
                        return pyc_rt::heap::raise_msg("AttributeError", "readonly attribute");
                    }
                    if *kind == abi3_ext::T_OBJECT || *kind == abi3_ext::T_OBJECT_EX {
                        let slot =
                            unsafe { (data_addr as *mut u8).offset(*offset) as *mut HPyField };
                        unsafe {
                            hpy_field_store(
                                ctx_addr as *mut HPyContext,
                                self_h,
                                slot,
                                HPy::from_val(val),
                            );
                        }
                        return PyVal::NONE;
                    }
                    unsafe {
                        abi3_ext::write_c_member(data_addr as *mut u8, *kind, *offset, 0, val);
                    }
                    return PyVal::NONE;
                }
                if let Some((_, _, saddr, clos)) = gss2.iter().find(|(n, ..)| n == &attr) {
                    if *saddr == 0 {
                        return pyc_rt::heap::raise_msg(
                            "AttributeError",
                            format!("attribute '{attr}' of '{tname_sa}' objects is not writable"),
                        );
                    }
                    let setter: HPyFuncSetter = unsafe { std::mem::transmute(*saddr) };
                    let _ = unsafe {
                        setter(
                            ctx_addr as *mut HPyContext,
                            self_h,
                            HPy::from_val(val),
                            *clos as *mut c_void,
                        )
                    };
                    return PyVal::NONE;
                }
                pyc_rt::heap::raise_msg(
                    "AttributeError",
                    format!("'{tname_sa}' object has no attribute '{attr}'"),
                )
            }),
        ));
    }

    if let Some(fa) = meta.tp_repr {
        attrs.push((
            "__repr__".to_owned(),
            make_fn("__repr__", move |_, _| {
                let f: HPyFuncUnary = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.tp_str {
        attrs.push((
            "__str__".to_owned(),
            make_fn("__str__", move |_, _| {
                let f: HPyFuncUnary = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.tp_call {
        attrs.push((
            "__call__".to_owned(),
            make_fn("__call__", move |args, kw| {
                let (hargs, kwtup) = build_hpy_args_kw(args, kw);
                let f: HPyFuncKeywords = unsafe { std::mem::transmute(fa) };
                let r = unsafe {
                    f(
                        ctx_addr as *mut HPyContext,
                        self_h,
                        hargs.as_ptr(),
                        args.len(),
                        kwtup,
                    )
                };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.tp_richcompare {
        for (dunder, opid) in [
            ("__lt__", 0 as c_int),
            ("__le__", 1),
            ("__eq__", 2),
            ("__ne__", 3),
            ("__gt__", 4),
            ("__ge__", 5),
        ] {
            attrs.push((
                dunder.to_owned(),
                make_fn(dunder, move |args, _| {
                    let Some(&rhs) = args.first() else {
                        return with_rt(|rt| rt.not_implemented);
                    };
                    let f: HPyFuncRichCmp = unsafe { std::mem::transmute(fa) };
                    let r = unsafe {
                        f(
                            ctx_addr as *mut HPyContext,
                            self_h,
                            HPy::from_val(rhs),
                            opid,
                        )
                    };
                    if r.i == 0 { PyVal::NONE } else { r.to_val() }
                }),
            ));
        }
    }
    if let Some(fa) = meta.tp_hash {
        attrs.push((
            "__hash__".to_owned(),
            make_fn("__hash__", move |_, _| {
                let f: HPyFuncHash = unsafe { std::mem::transmute(fa) };
                let h = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                pyc_rt::heap::make_int(h as i64)
            }),
        ));
    }
    for (dunder, slot_fn) in [
        ("__add__", meta.nb_add),
        ("__sub__", meta.nb_sub),
        ("__mul__", meta.nb_mul),
    ] {
        if let Some(fa) = slot_fn {
            attrs.push((
                dunder.to_owned(),
                make_fn(dunder, move |args, _| {
                    let Some(&rhs) = args.first() else {
                        return with_rt(|rt| rt.not_implemented);
                    };
                    let f: HPyFuncBinary = unsafe { std::mem::transmute(fa) };
                    let r = unsafe { f(ctx_addr as *mut HPyContext, self_h, HPy::from_val(rhs)) };
                    if r.i == 0 { PyVal::NONE } else { r.to_val() }
                }),
            ));
        }
    }
    if let Some(fa) = meta.nb_neg {
        attrs.push((
            "__neg__".to_owned(),
            make_fn("__neg__", move |_, _| {
                let f: HPyFuncUnary = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.sq_len.or(meta.mp_len) {
        attrs.push((
            "__len__".to_owned(),
            make_fn("__len__", move |_, _| {
                let f: HPyFuncLen = unsafe { std::mem::transmute(fa) };
                let n = unsafe { f(ctx_addr as *mut HPyContext, self_h) };
                pyc_rt::heap::make_int(n as i64)
            }),
        ));
    }
    if let Some(fa) = meta.mp_sub {
        attrs.push((
            "__getitem__".to_owned(),
            make_fn("__getitem__", move |args, _| {
                let Some(&k) = args.first() else {
                    return PyVal::NONE;
                };
                let f: HPyFuncBinary = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h, HPy::from_val(k)) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    } else if let Some(fa) = meta.sq_item {
        attrs.push((
            "__getitem__".to_owned(),
            make_fn("__getitem__", move |args, _| {
                let Some(idx) = args.first().and_then(|&x| pyc_rt::heap::as_i64(x)) else {
                    return pyc_rt::heap::raise_msg("TypeError", "sequence index must be int");
                };
                let f: HPyFuncSsizeArg = unsafe { std::mem::transmute(fa) };
                let r = unsafe { f(ctx_addr as *mut HPyContext, self_h, idx as isize) };
                if r.i == 0 { PyVal::NONE } else { r.to_val() }
            }),
        ));
    }
    if let Some(fa) = meta.mp_ass_sub {
        attrs.push((
            "__setitem__".to_owned(),
            make_fn("__setitem__", move |args, _| {
                if args.len() < 2 {
                    return PyVal::NONE;
                }
                let f: HPyFuncObjObjArg = unsafe { std::mem::transmute(fa) };
                let _ = unsafe {
                    f(
                        ctx_addr as *mut HPyContext,
                        self_h,
                        HPy::from_val(args[0]),
                        HPy::from_val(args[1]),
                    )
                };
                PyVal::NONE
            }),
        ));
    }

    if let Some(id) = inst_val.as_obj() {
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PycObj::NativeObj { attrs: ma, .. } = o {
                *ma = attrs;
            }
        });
    }
    (HPy::from_val(inst_val), data)
}

pub(super) unsafe extern "C" fn hpy_type_from_spec(
    ctx: *mut HPyContext,
    spec: *mut HPyTypeSpec,
    _params: *mut HPyTypeSpecParam,
) -> HPy {
    if spec.is_null() {
        return HPy::NULL;
    }
    let name = if unsafe { (*spec).name.is_null() } {
        "HPyType".to_owned()
    } else {
        unsafe { CStr::from_ptr((*spec).name) }
            .to_string_lossy()
            .into_owned()
    };
    let short_name = name.rsplit('.').next().unwrap_or(&name).to_owned();
    let mut meta = HpyTypeMeta {
        name: name.clone(),
        basicsize: unsafe { (*spec).basicsize.max(0) as usize },
        methods: Vec::new(),
        members: Vec::new(),
        getsets: Vec::new(),
        tp_new: None,
        tp_init: None,
        tp_destroy: None,
        tp_repr: None,
        tp_str: None,
        tp_call: None,
        tp_richcompare: None,
        tp_hash: None,
        nb_add: None,
        nb_sub: None,
        nb_mul: None,
        nb_neg: None,
        sq_len: None,
        sq_item: None,
        mp_len: None,
        mp_sub: None,
        mp_ass_sub: None,
    };

    let mut dp = unsafe { (*spec).defines };
    while !dp.is_null() && unsafe { !(*dp).is_null() } {
        let d = unsafe { *dp };
        let kind = unsafe { (*d).kind };
        match kind {
            HPY_DEF_KIND_METH => {
                let m = unsafe { (*d).data.meth };
                if !m.name.is_null() && !m.impl_fn.is_null() {
                    let mname = unsafe { CStr::from_ptr(m.name) }
                        .to_string_lossy()
                        .into_owned();
                    meta.methods.push((mname, m.impl_fn as usize, m.signature));
                }
            }
            HPY_DEF_KIND_SLOT => {
                let s = unsafe { (*d).data.slot };
                if !s.impl_fn.is_null() {
                    let addr = Some(s.impl_fn as usize);
                    match s.slot {
                        HPY_TP_NEW => meta.tp_new = addr,
                        HPY_TP_INIT => meta.tp_init = addr,
                        HPY_TP_DESTROY => meta.tp_destroy = addr,
                        HPY_TP_REPR => meta.tp_repr = addr,
                        HPY_TP_STR => meta.tp_str = addr,
                        HPY_TP_CALL => meta.tp_call = addr,
                        HPY_TP_RICHCOMPARE => meta.tp_richcompare = addr,
                        HPY_TP_HASH => meta.tp_hash = addr,
                        HPY_NB_ADD => meta.nb_add = addr,
                        HPY_NB_SUBTRACT => meta.nb_sub = addr,
                        HPY_NB_MULTIPLY => meta.nb_mul = addr,
                        HPY_NB_NEGATIVE => meta.nb_neg = addr,
                        HPY_SQ_LENGTH => meta.sq_len = addr,
                        HPY_SQ_ITEM => meta.sq_item = addr,
                        HPY_MP_LENGTH => meta.mp_len = addr,
                        HPY_MP_SUBSCRIPT => meta.mp_sub = addr,
                        HPY_MP_ASS_SUBSCRIPT => meta.mp_ass_sub = addr,
                        _ => {}
                    }
                }
            }
            HPY_DEF_KIND_MEMBER => {
                let mem = unsafe { (*d).data.member };
                if !mem.name.is_null() {
                    let mname = unsafe { CStr::from_ptr(mem.name) }
                        .to_string_lossy()
                        .into_owned();
                    meta.members
                        .push((mname, mem.kind, mem.offset, mem.readonly));
                }
            }
            HPY_DEF_KIND_GETSET => {
                let gs = unsafe { (*d).data.getset };
                if !gs.name.is_null() {
                    let gname = unsafe { CStr::from_ptr(gs.name) }
                        .to_string_lossy()
                        .into_owned();
                    meta.getsets.push((
                        gname,
                        gs.getter_impl as usize,
                        gs.setter_impl as usize,
                        gs.closure as usize,
                    ));
                }
            }
            _ => {}
        }
        dp = unsafe { dp.add(1) };
    }

    let meta_arc = Arc::new(meta);
    let ty_val = with_rt_mut(|rt| {
        rt.alloc(PycObj::NativeObj {
            type_name: format!("type({name})"),
            attrs: Vec::new(),
            payload: NativePayload(Arc::clone(&meta_arc) as Arc<dyn std::any::Any + Send + Sync>),
        })
    });
    let ty_h = HPy::from_val(ty_val);
    let ctx_addr = ctx as usize;
    let m_call = Arc::clone(&meta_arc);
    let call_fn = make_fn("__call__", move |args, kw| {
        let cptr = ctx_addr as *mut HPyContext;
        let (hargs, kwtup) = build_hpy_args_kw(args, kw);
        let inst_h = if let Some(new_addr) = m_call.tp_new {
            let f: HPyFuncNew = unsafe { std::mem::transmute(new_addr) };
            unsafe { f(cptr, ty_h, hargs.as_ptr(), args.len() as isize, kwtup) }
        } else {
            alloc_hpy_instance(cptr, ty_h, &m_call).0
        };
        if inst_h.i == 0 {
            return PyVal::NONE;
        }
        if let Some(init_addr) = m_call.tp_init {
            let f: HPyFuncInit = unsafe { std::mem::transmute(init_addr) };
            let rc = unsafe { f(cptr, inst_h, hargs.as_ptr(), args.len() as isize, kwtup) };
            if rc < 0 {
                dec_ref(inst_h.to_val());
                return PyVal::NONE;
            }
        }
        inst_h.to_val()
    });
    let inst_check = make_fn("__instancecheck__", move |args, _| {
        let Some(&obj) = args.first() else {
            return PyVal::FALSE;
        };
        let matched = extract_hpy_inst_payload(obj).is_some_and(|p| p.type_bits == ty_h.i);
        PyVal::from_bool(matched)
    });
    let repr_s = format!("<class '{name}'>");
    let repr_fn = make_fn("__repr__", move |_, _| {
        pyc_rt::heap::make_str(repr_s.clone())
    });
    let name_val = pyc_rt::heap::make_str(short_name);

    if let Some(id) = ty_val.as_obj() {
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PycObj::NativeObj { attrs, .. } = o {
                *attrs = vec![
                    ("__call__".to_owned(), call_fn),
                    ("__instancecheck__".to_owned(), inst_check),
                    ("__name__".to_owned(), name_val),
                    ("__repr__".to_owned(), repr_fn),
                ];
            }
        });
    }
    hpy_owned(ty_val)
}

pub(super) unsafe extern "C" fn hpy_new(
    ctx: *mut HPyContext,
    h_type: HPy,
    data: *mut *mut c_void,
) -> HPy {
    let Some(meta) = extract_hpy_type_meta(h_type) else {
        let _ = pyc_rt::heap::raise_msg("TypeError", "HPy_New requires an HPy type");
        return HPy::NULL;
    };
    let (inst_h, ptr) = alloc_hpy_instance(ctx, h_type, &meta);
    if !data.is_null() {
        unsafe { *data = ptr };
    }
    inst_h
}

pub(super) unsafe extern "C" fn hpy_as_struct_object(_ctx: *mut HPyContext, h: HPy) -> *mut c_void {
    extract_hpy_inst_payload(h.to_val()).map_or(std::ptr::null_mut(), |p| p.data_ptr as *mut c_void)
}

pub(super) unsafe extern "C" fn hpy_getattr_s(
    _ctx: *mut HPyContext,
    obj: HPy,
    name: *const c_char,
) -> HPy {
    if name.is_null() {
        return HPy::NULL;
    }
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let res = ops::py_getattr(obj.to_val(), &attr);
    if ops::has_exc() {
        HPy::NULL
    } else {
        hpy_owned(res)
    }
}

pub(super) unsafe extern "C" fn hpy_setattr_s(
    _ctx: *mut HPyContext,
    obj: HPy,
    name: *const c_char,
    val: HPy,
) -> c_int {
    if name.is_null() {
        return -1;
    }
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    ops::py_setattr(obj.to_val(), &attr, val.to_val());
    if ops::has_exc() { -1 } else { 0 }
}

pub(super) unsafe extern "C" fn hpy_hasattr_s(
    _ctx: *mut HPyContext,
    obj: HPy,
    name: *const c_char,
) -> c_int {
    if name.is_null() {
        return 0;
    }
    let attr = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let _ = ops::py_getattr(obj.to_val(), &attr);
    if ops::has_exc() {
        ops::clear_exc();
        0
    } else {
        1
    }
}

pub(super) unsafe extern "C" fn hpy_repr(_ctx: *mut HPyContext, h: HPy) -> HPy {
    let s = fmt::py_repr(h.to_val());
    hpy_owned(pyc_rt::heap::make_str(s))
}

pub(super) unsafe extern "C" fn hpy_str(_ctx: *mut HPyContext, h: HPy) -> HPy {
    let s = fmt::py_str(h.to_val());
    hpy_owned(pyc_rt::heap::make_str(s))
}

pub(super) unsafe extern "C" fn hpy_is_true(_ctx: *mut HPyContext, h: HPy) -> c_int {
    c_int::from(ops::py_truthy(h.to_val()))
}

pub(super) unsafe extern "C" fn hpy_richcompare_bool(
    _ctx: *mut HPyContext,
    v: HPy,
    w: HPy,
    op: c_int,
) -> c_int {
    let av = v.to_val();
    let bv = w.to_val();
    let res = match op {
        0 => ops::py_cmp(ops::CMP_LT, av, bv),
        1 => ops::py_cmp(ops::CMP_LTE, av, bv),
        2 => ops::py_cmp(ops::CMP_EQ, av, bv),
        3 => ops::py_cmp(ops::CMP_NOTEQ, av, bv),
        4 => ops::py_cmp(ops::CMP_GT, av, bv),
        5 => ops::py_cmp(ops::CMP_GTE, av, bv),
        _ => PyVal::FALSE,
    };
    if ops::has_exc() {
        -1
    } else {
        c_int::from(ops::py_truthy(res))
    }
}

pub(super) unsafe extern "C" fn hpy_type(_ctx: *mut HPyContext, obj: HPy) -> HPy {
    if let Some(p) = extract_hpy_inst_payload(obj.to_val()) {
        return hpy_owned(PyVal::from_bits(p.type_bits));
    }
    let ty = with_rt(|rt| rt.type_of(obj.to_val()));
    hpy_owned(ty)
}

pub(super) unsafe extern "C" fn hpy_typecheck(_ctx: *mut HPyContext, obj: HPy, tp: HPy) -> c_int {
    if let Some(p) = extract_hpy_inst_payload(obj.to_val()) {
        return c_int::from(p.type_bits == tp.i);
    }
    let isinst = with_rt(|rt| {
        rt.builtins
            .get("isinstance")
            .copied()
            .unwrap_or(PyVal::NONE)
    });
    let r = ops::call_value(isinst, &[obj.to_val(), tp.to_val()], &[]);
    if ops::has_exc() {
        ops::clear_exc();
        0
    } else {
        c_int::from(ops::py_truthy(r))
    }
}

pub(super) unsafe extern "C" fn hpy_bool_from_bool(_ctx: *mut HPyContext, v: c_int) -> HPy {
    HPy::from_val(PyVal::from_bool(v != 0))
}

pub(super) unsafe extern "C" fn hpy_module_create(
    ctx: *mut HPyContext,
    def: *mut HPyModuleDef,
) -> HPy {
    if def.is_null() {
        return HPy::NULL;
    }
    let name = if unsafe { (*def).name.is_null() } {
        "hpy_ext".to_owned()
    } else {
        unsafe { CStr::from_ptr((*def).name) }
            .to_string_lossy()
            .into_owned()
    };

    let mod_val = with_rt_mut(|rt| {
        let ns = rt.make_str(name.clone());
        rt.alloc(PycObj::Module {
            name: name.clone(),
            attrs: pyc_rt::OrderedAttrMap::from_vec(vec![("__name__".to_owned(), ns)]),
        })
    });
    let self_h = HPy::from_val(mod_val);
    let ctx_addr = ctx as usize;

    let mut attrs = vec![("__name__".to_owned(), pyc_rt::heap::make_str(name))];
    let mut exec_slots: Vec<usize> = Vec::new();

    let mut dp = unsafe { (*def).defines };
    while !dp.is_null() && unsafe { !(*dp).is_null() } {
        let d = unsafe { *dp };
        let kind = unsafe { (*d).kind };
        if kind == HPY_DEF_KIND_METH {
            let m = unsafe { (*d).data.meth };
            if !m.name.is_null() && !m.impl_fn.is_null() {
                let mname = unsafe { CStr::from_ptr(m.name) }
                    .to_string_lossy()
                    .into_owned();
                let impl_addr = m.impl_fn as usize;
                let sig = m.signature;
                let f = make_fn(&mname, move |args, kw| {
                    invoke_hpy_method(ctx_addr, self_h, impl_addr, sig, args, kw)
                });
                attrs.push((mname, f));
            }
        } else if kind == HPY_DEF_KIND_SLOT {
            let s = unsafe { (*d).data.slot };
            if s.slot == HPY_MOD_EXEC && !s.impl_fn.is_null() {
                exec_slots.push(s.impl_fn as usize);
            }
        }
        dp = unsafe { dp.add(1) };
    }

    if let Some(id) = mod_val.as_obj() {
        let _ = pyc_rt::arena::with_obj_mut(id, |o| {
            if let PycObj::Module { attrs: ma, .. } = o {
                *ma = pyc_rt::OrderedAttrMap::from_vec(attrs);
            }
        });
    }

    for exec_addr in exec_slots {
        let efn: HPyFuncModExec = unsafe { std::mem::transmute(exec_addr) };
        let rc = unsafe { efn(ctx, self_h) };
        if rc < 0 {
            return HPy::NULL;
        }
    }
    self_h
}

pub(super) fn get_hpy_ctx() -> *mut HPyContext {
    static CTX_ADDR: OnceLock<usize> = OnceLock::new();
    *CTX_ADDR.get_or_init(|| {
        let exc = |n: &str| {
            HPy::from_val(with_rt(|rt| {
                rt.exc_classes.get(n).copied().unwrap_or(PyVal::NONE)
            }))
        };
        let b = Box::new(HPyContext {
            abi_version: 9,
            h_none: HPy::from_val(PyVal::NONE),
            h_true: HPy::from_val(PyVal::TRUE),
            h_false: HPy::from_val(PyVal::FALSE),
            h_value_error: exc("ValueError"),
            h_type_error: exc("TypeError"),
            h_runtime_error: exc("RuntimeError"),
            h_zero_div_error: exc("ZeroDivisionError"),
            h_index_error: exc("IndexError"),
            h_key_error: exc("KeyError"),
            ctx_dup: hpy_dup,
            ctx_close: hpy_close,
            ctx_module_create: hpy_module_create,
            ctx_long_from_ll: hpy_long_from_ll,
            ctx_long_as_ll: hpy_long_as_ll,
            ctx_float_from_f64: hpy_float_from_f64,
            ctx_float_as_f64: hpy_float_as_f64,
            ctx_unicode_from_str: hpy_unicode_from_str,
            ctx_unicode_as_utf8: hpy_unicode_as_utf8,
            ctx_bytes_from_str: hpy_bytes_from_str,
            ctx_bytes_as_str: hpy_bytes_as_str,
            ctx_bytes_size: hpy_bytes_size,
            ctx_list_new: hpy_list_new,
            ctx_list_append: hpy_list_append,
            ctx_tuple_from_array: hpy_tuple_from_array,
            ctx_dict_new: hpy_dict_new,
            ctx_length: hpy_length,
            ctx_getitem: hpy_getitem,
            ctx_getitem_i: hpy_getitem_i,
            ctx_setitem: hpy_setitem,
            ctx_setitem_s: hpy_setitem_s,
            ctx_add: hpy_add,
            ctx_sub: hpy_sub,
            ctx_mul: hpy_mul,
            ctx_call_tuple_dict: hpy_call_tuple_dict,
            ctx_err_set_string: hpy_err_set_string,
            ctx_err_occurred: hpy_err_occurred,
            ctx_err_clear: hpy_err_clear,
            ctx_field_store: hpy_field_store,
            ctx_field_load: hpy_field_load,
            ctx_global_store: hpy_global_store,
            ctx_global_load: hpy_global_load,
            ctx_tracker_new: hpy_tracker_new,
            ctx_tracker_add: hpy_tracker_add,
            ctx_tracker_forget_all: hpy_tracker_forget_all,
            ctx_tracker_close: hpy_tracker_close,
            ctx_type_from_spec: hpy_type_from_spec,
            ctx_new: hpy_new,
            ctx_as_struct_object: hpy_as_struct_object,
            ctx_getattr_s: hpy_getattr_s,
            ctx_setattr_s: hpy_setattr_s,
            ctx_hasattr_s: hpy_hasattr_s,
            ctx_repr: hpy_repr,
            ctx_str: hpy_str,
            ctx_is_true: hpy_is_true,
            ctx_richcompare_bool: hpy_richcompare_bool,
            ctx_type: hpy_type,
            ctx_typecheck: hpy_typecheck,
            ctx_bool_from_bool: hpy_bool_from_bool,
        });
        Box::into_raw(b) as usize
    }) as *mut HPyContext
}
