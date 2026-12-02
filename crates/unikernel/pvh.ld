/* Linker script for chaOS direct x86_64 PVH ELF boot (`-kernel chaos.elf`). */
ENTRY(_pvh_start)

PHDRS
{
    note   PT_NOTE FLAGS(4); /* R   */
    rodata PT_LOAD FLAGS(4); /* R   */
    text   PT_LOAD FLAGS(5); /* R+X */
    data   PT_LOAD FLAGS(6); /* R+W */
}

SECTIONS
{
    . = 0x00100000; /* 1 MiB physical load base */

    .note.Xen : ALIGN(4) {
        KEEP(*(.note.Xen))
    } :rodata :note

    .rodata : ALIGN(4096) {
        *(.rodata .rodata.*)
    } :rodata

    .text : ALIGN(4096) {
        KEEP(*(.text.pvh_entry))
        *(.text .text.*)
    } :text

    .data : ALIGN(4096) {
        *(.data .data.*)
    } :data

    /* Boot page tables and 64 KiB stack live outside [__chaos_bss_start, __chaos_bss_end)
       so zeroing .bss in 64-bit mode never clears live CR3 or RSP. */
    .pvh_boot (NOLOAD) : ALIGN(4096) {
        __chaos_pvh_pml4 = .;
        . += 4096;
        __chaos_pvh_pdpt = .;
        . += 4096;
        __chaos_pvh_pd0 = .;
        . += 4 * 4096;
        . = ALIGN(16);
        __chaos_pvh_stack_bottom = .;
        . += 65536;
        __chaos_pvh_stack_top = .;
    } :data

    .bss (NOLOAD) : ALIGN(4096) {
        __chaos_bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4096);
        __chaos_bss_end = .;
    } :data

    __chaos_kernel_end = ALIGN(4096);

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment*)
    }
}
