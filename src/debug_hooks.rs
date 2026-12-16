//! Debug instrumentation driven by a JIT's debugger: sites that call into its runtime when their
//! flag byte is set, and user variables kept in one stack slot laid out by the debugger.

use cranelift_codegen::ir::{AbiParam, DebugTag, Inst, Signature};

use crate::prelude::*;

/// A site's id, the flag byte that arms it, and what it calls when the flag is set. The flag must
/// stay valid for as long as the code does.
pub struct SiteCode {
    pub id: u32,
    pub flag: *const u8,
    /// Called with the site's id and the address of the function's state slot.
    pub entry: extern "C" fn(u32, usize),
}

/// Where an instrumented function keeps its variables: each listed local lives in the state slot
/// at its offset. A return place passed indirectly stays in the caller's memory, and its offset
/// holds its address instead. `size` must be a multiple of `align`, which is at most 16.
pub struct StateLayout {
    pub size: u32,
    pub align: u32,
    pub offsets: FxHashMap<Local, u32>,
}

/// An instrumented function as compiled: where its frame keeps the state slot, and where each
/// call a terminator makes returns to.
pub struct CompiledFrame {
    /// How far above the stack pointer, once the prologue has run, the state slot starts.
    pub state_above_sp: u32,
    /// Return addresses as offsets from the function's start, with the block whose terminator makes
    /// the call.
    pub calls: Vec<(u32, BasicBlock)>,
}

/// `extra_fns` is called once per build. For each function compiled, `instrument` is called,
/// then `site` per location, then `compiled` if it was instrumented. `vtable` follows once the
/// build is finalised.
pub trait DebugHooks {
    /// Functions to compile into this build that the program itself may never call, for the
    /// debugger to call by symbol. `fns` is every function the build already contains.
    fn extra_fns<'tcx>(
        &mut self,
        _tcx: TyCtxt<'tcx>,
        _fns: &[Instance<'tcx>],
    ) -> Vec<Instance<'tcx>> {
        Vec::new()
    }

    /// `None` leaves the function uninstrumented.
    fn instrument<'tcx>(
        &mut self,
        tcx: TyCtxt<'tcx>,
        instance: Instance<'tcx>,
    ) -> Option<StateLayout>;

    /// Asked for each statement, and for the terminator (`statement_index == len`).
    fn site<'tcx>(
        &mut self,
        tcx: TyCtxt<'tcx>,
        instance: Instance<'tcx>,
        loc: Location,
    ) -> Option<SiteCode>;

    fn compiled<'tcx>(&mut self, _: TyCtxt<'tcx>, _: Instance<'tcx>, _: CompiledFrame) {}

    /// Called once the build is finalised, for each vtable it defines: values whose vtable is at
    /// `addr` have type `ty`.
    fn vtable<'tcx>(&mut self, _: TyCtxt<'tcx>, _: Ty<'tcx>, _: usize) {}
}

pub(crate) struct Instrumented<'a> {
    pub(crate) hooks: &'a mut (dyn DebugHooks + 'static),
    pub(crate) state: StackSlot,
    pub(crate) offsets: FxHashMap<Local, u32>,
    /// The block being compiled, which `tag_call` tags its calls with.
    pub(crate) block: BasicBlock,
}

pub(crate) fn tag_call(fx: &mut FunctionCx<'_, '_, '_>, call: Inst) {
    let Some(debug) = &fx.debug else { return };
    fx.bcx.func.debug_tags.set(call, [DebugTag::User(debug.block.as_u32())]);
}

/// Reads back what `tag_call` tagged. Cranelift copies a call's tags to the instructions that load
/// its callee's address too; only the call's own are `PostCall`, at its return address.
#[cfg(feature = "jit")]
pub(crate) fn compiled_frame(
    code: &cranelift_codegen::CompiledCode,
    state: StackSlot,
) -> CompiledFrame {
    use cranelift_codegen::MachDebugTagPos;

    let calls = code
        .buffer
        .debug_tags()
        .filter_map(|tags| match (tags.pos, tags.tags) {
            (MachDebugTagPos::PostCall, &[DebugTag::User(block)]) => {
                Some((tags.offset, BasicBlock::from_u32(block)))
            }
            _ => None,
        })
        .collect();
    let layout = code.buffer.frame_layout().expect("Cranelift records every frame's layout");
    CompiledFrame { state_above_sp: layout.stackslots[state].offset, calls }
}

/// Where an instrumented function's debugger placed `local` in its state slot.
pub(crate) fn state_offset(fx: &FunctionCx<'_, '_, '_>, local: Local) -> Option<u32> {
    fx.debug.as_ref()?.offsets.get(&local).copied()
}

pub(crate) fn state_place<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    local: Local,
    layout: TyAndLayout<'tcx>,
) -> Option<CPlace<'tcx>> {
    let offset = state_offset(fx, local)?;
    let state = fx.debug.as_ref()?.state;
    Some(CPlace::for_ptr(Pointer::stack_slot(state).offset_i64(fx, offset.into()), layout))
}

/// Stores the address of a return place passed indirectly at the return place's offset.
pub(crate) fn save_return_pointer(fx: &mut FunctionCx<'_, '_, '_>, ret_ptr: Value) {
    let Some(offset) = state_offset(fx, RETURN_PLACE) else { return };
    let state = fx.debug.as_ref().unwrap().state;
    Pointer::stack_slot(state).offset_i64(fx, offset.into()).store(
        fx,
        ret_ptr,
        MemFlagsData::trusted(),
    );
}

/// Emits a site at `loc` if the hooks want one, returning the block that code continues in.
pub(crate) fn emit_site(fx: &mut FunctionCx<'_, '_, '_>, block: Block, loc: Location) -> Block {
    let Some(debug) = &mut fx.debug else { return block };
    let Some(site) = debug.hooks.site(fx.tcx, fx.instance, loc) else { return block };
    let state = debug.state;

    let flag_addr = fx.bcx.ins().iconst(fx.pointer_type, site.flag as i64);
    let flag = fx.bcx.ins().load(types::I8, MemFlagsData::trusted(), flag_addr, 0);
    let cold = fx.bcx.create_block();
    let cont = fx.bcx.create_block();
    fx.bcx.set_cold_block(cold);
    fx.bcx.ins().brif(flag, cold, &[], cont, &[]);

    fx.bcx.switch_to_block(cold);
    let mut sig = Signature::new(fx.target_config.default_call_conv);
    sig.params = vec![AbiParam::new(types::I32), AbiParam::new(fx.pointer_type)];
    let sig = fx.bcx.import_signature(sig);
    let id = fx.bcx.ins().iconst(types::I32, i64::from(site.id));
    let state = fx.bcx.ins().stack_addr(fx.pointer_type, state, 0);
    let entry = fx.bcx.ins().iconst(fx.pointer_type, site.entry as usize as i64);
    fx.bcx.ins().call_indirect(sig, entry, &[id, state]);
    fx.bcx.ins().jump(cont, &[]);

    // Clif comments attach to the block's last instruction, so it must have one.
    fx.bcx.switch_to_block(cont);
    fx.bcx.ins().nop();
    cont
}
